"""Explicit source representation, bounded-distance BCH decoder and bit channels.

No physical fading/modulator or packet loss model is implied by these bit channels.
The receiver never consults transmitted bits to decide which words to correct.
"""
from functools import lru_cache
from itertools import combinations
import hashlib
import math
import warnings

import numpy as np
from scipy.signal import resample_poly
from pystoi import stoi


def seed_for(base, *labels):
    """Order-independent deterministic streams; unaffected by Python hash salt."""
    token = "|".join(map(str, (base,) + labels)).encode()
    return int.from_bytes(hashlib.sha256(token).digest()[:8], "big")


def normalize_audio(samples, original_fs, target_fs=8000, seconds=5.0):
    x = np.asarray(samples, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=1)
    if x.ndim != 1 or not np.isfinite(x).all():
        raise ValueError("Audio must be finite mono/stereo samples.")
    divisor = math.gcd(int(original_fs), int(target_fs))
    if original_fs != target_fs:
        x = resample_poly(x, target_fs // divisor, original_fs // divisor)
    length = int(round(seconds * target_fs))
    if length % 2 or len(x) < length:
        raise ValueError("Use an even sample count and a recording >= requested duration.")
    offset = (len(x) - length) // 2
    x = x[offset:offset + length]
    x = x - x.mean()
    peak = np.max(np.abs(x))
    if peak < 1e-6:
        raise ValueError("Silent recording; no valid speech-quality evaluation.")
    return x * (0.95 / peak)


def source_encode(x):
    """One-level orthonormal Haar, approximation only, fixed signed 8-bit quantizer.

    Details are deliberately omitted. This is a simple lossy source representation,
    not a new speech codec. Range = +/-sqrt(2), step=sqrt(2)/127. Two's complement,
    most-significant bit first. Decoder constants are known a priori at both ends.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or len(x) % 2 or np.max(np.abs(x)) > 1.000001:
        raise ValueError("Expected even-length mono audio with |x|<=1.")
    approximation = (x[0::2] + x[1::2]) / np.sqrt(2)
    q = np.clip(np.rint(approximation * 127 / np.sqrt(2)), -127, 127).astype(np.int8)
    return np.unpackbits(q.view(np.uint8), bitorder="big")


def source_decode(bits):
    bits = np.asarray(bits, dtype=np.uint8)
    if len(bits) % 8:
        raise ValueError("Source bit count must be divisible by 8.")
    q = np.packbits(bits, bitorder="big").view(np.int8).astype(np.float64)
    # An error can produce -128; it is decoded as received, without oracle repair.
    return np.repeat(q / 127.0, 2)


class BCH31:
    """Systematic binary BCH(31,16,7), t=3, bounded-distance syndrome lookup.

    GF(32) primitive polynomial: x^5+x^2+1 (37).
    g(x)=x^15+x^11+x^10+x^9+x^8+x^7+x^5+x^3+x^2+x+1 (0x8faf).
    All error patterns of weight <=3 have distinct syndromes. For other syndromes
    decoding is declared unresolved and the received systematic bits pass through.
    Some >3-error patterns are miscorrected, as in bounded-distance decoding;
    an apparently successful decoder status is NOT a guarantee of correct payload.
    """
    n, k, t, generator = 31, 16, 3, 0x8FAF

    def __init__(self):
        self.weights = (np.uint32(1) << np.arange(30, -1, -1, dtype=np.uint32))
        self.message_weights = (np.uint32(1) << np.arange(15, -1, -1, dtype=np.uint32))
        self.encoder, self.error_lut = self._tables()

    @staticmethod
    def remainder(values):
        r = np.asarray(values, dtype=np.uint32).copy()
        for shift in range(15, -1, -1):
            r ^= ((r >> (15 + shift)) & 1) * np.uint32(0x8FAF << shift)
        return r

    @staticmethod
    @lru_cache(maxsize=1)
    def _tables():
        shifted = np.arange(65536, dtype=np.uint32) << 15
        encoder = shifted ^ BCH31.remainder(shifted)
        masks = [0]
        for weight in range(1, 4):
            masks.extend(sum(1 << p for p in positions)
                         for positions in combinations(range(31), weight))
        masks = np.asarray(masks, dtype=np.uint32)
        syndromes = BCH31.remainder(masks)
        if len(np.unique(syndromes)) != len(masks):
            raise RuntimeError("Invalid BCH generator: colliding <=3-error syndromes.")
        lut = np.full(32768, -1, dtype=np.int64)
        lut[syndromes] = masks
        return encoder, lut

    def encode(self, bits, block_multiple=1):
        bits = np.asarray(bits, dtype=np.uint8)
        alignment = self.k * int(block_multiple)
        padding = (-len(bits)) % alignment
        padded = np.pad(bits, (0, padding))
        words = padded.reshape(-1, self.k) @ self.message_weights
        encoded = self.encoder[words]
        return ((encoded[:, None] >> np.arange(30, -1, -1)) & 1).astype(np.uint8).ravel(), padding

    def decode(self, received):
        r = np.asarray(received, dtype=np.uint8).reshape(-1, self.n) @ self.weights
        syndrome = self.remainder(r)
        correction = self.error_lut[syndrome]
        unresolved = correction < 0
        corrected = r ^ np.where(unresolved, 0, correction).astype(np.uint32)
        message = ((corrected[:, None] >> np.arange(30, 14, -1)) & 1).astype(np.uint8)
        return message.ravel(), unresolved


def interleave(bits, depth):
    """D consecutive 31-bit codewords; write rows and transmit columns."""
    bits = np.asarray(bits, dtype=np.uint8)
    if int(depth) < 1 or len(bits) % (31 * int(depth)):
        raise ValueError("Full D x 31 blocks required.")
    return bits.reshape(-1, int(depth), 31).transpose(0, 2, 1).ravel()


def deinterleave(bits, depth):
    return np.asarray(bits, dtype=np.uint8).reshape(-1, 31, int(depth)).transpose(0, 2, 1).ravel()


def channel_errors(length, target_ber, bad_mean, rng, p_good=0.001, p_bad=0.5):
    """BSC if bad_mean=0; stationary Gilbert-Elliott process otherwise.

    bad_mean means mean duration of BAD STATE in transmitted bit intervals;
    it is not the mean consecutive error-run length. Expected BER is matched.
    Individual finite-length realizations are not forcibly BER-matched.
    """
    if not (0 <= target_ber <= 1) or length < 1:
        raise ValueError("Invalid BER or bit count.")
    if bad_mean == 0:
        mask = (rng.random(length) < target_ber).astype(np.uint8)
        return mask, {"p_good": target_ber, "p_bad": target_ber, "p_gb": 0.,
                      "p_bg": 0., "bad_occupancy": 0.}
    if not p_good < target_ber < p_bad or bad_mean < 1:
        raise ValueError("GE requires p_good < target BER < p_bad and bad_mean>=1.")
    pi_bad = (target_ber - p_good) / (p_bad - p_good)
    p_bg = 1.0 / bad_mean
    p_gb = pi_bad * p_bg / (1.0 - pi_bad)
    if p_gb > 1:
        raise ValueError("Requested stationary BER / bad-state duration is infeasible.")
    state_bad = bool(rng.random() < pi_bad)
    mask = np.empty(length, dtype=np.uint8)
    pos, bad_count = 0, 0
    while pos < length:
        span = min(int(rng.geometric(p_bg if state_bad else p_gb)), length - pos)
        mask[pos:pos + span] = rng.random(span) < (p_bad if state_bad else p_good)
        if state_bad:
            bad_count += span
        pos += span
        state_bad = not state_bad
    return mask, {"p_good": p_good, "p_bad": p_bad, "p_gb": p_gb, "p_bg": p_bg,
                  "bad_occupancy": bad_count / length}


def block_latency(depth, fs=8000):
    """Declared conservative store-and-forward block model, not measured latency.

    Source rate=fs/2*8; line rate=source_rate*31/16. Gather D codewords, send a
    complete interleaver block, then decode. Worst first-sample block wait =
    source gathering + block transmission = 2*D*31/line_rate. The common Haar
    pair lookahead and compute/network/propagation delays are excluded.
    No pipelined/minimum-latency interleaver claim is made.
    """
    line_bps = (fs / 2 * 8) * 31 / 16
    full_ms = 1000 * 2 * int(depth) * 31 / line_bps
    extra_ms = 1000 * 2 * (int(depth) - 1) * 31 / line_bps
    return full_ms, extra_ms, line_bps


def audio_metrics(reference, received, fs=8000, compute_stoi=True):
    x, y = np.asarray(reference), np.asarray(received)
    if x.shape != y.shape:
        raise ValueError("Reference and reconstructed audio lengths differ.")
    error = x - y
    mse = float(np.mean(error ** 2))
    snr = float(10 * np.log10((np.sum(x*x) + 1e-20) / (np.sum(error*error) + 1e-20)))
    frame_len = int(0.020 * fs)
    count = len(x) // frame_len
    xf, ef = x[:count*frame_len].reshape(count, -1), error[:count*frame_len].reshape(count, -1)
    energies = np.sum(xf * xf, axis=1)
    active = energies > max(1e-12, float(energies.max()) * 1e-4)
    frame_snr = 10 * np.log10((energies + 1e-20) / (np.sum(ef*ef, axis=1) + 1e-20))
    # This precise segmental-SNR definition is documented, not attributed to a standard.
    seg = float(np.mean(np.clip(frame_snr[active], -10, 35))) if np.any(active) else float("nan")
    intelligibility = float("nan")
    if compute_stoi:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            intelligibility = float(stoi(x, y, fs, extended=False))
        if caught:
            warnings.warn("STOI warning: " + "; ".join(str(w.message) for w in caught))
    return {"mse": mse, "snr_db": snr, "segsnr_db": seg, "stoi": intelligibility}
