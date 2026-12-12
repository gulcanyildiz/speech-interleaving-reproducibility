from itertools import combinations
import io
import tarfile

import numpy as np
import pytest
import soundfile as sf

from speechlink.core import (BCH31, audio_metrics, block_latency, channel_errors,
                             deinterleave, interleave, normalize_audio,
                             seed_for, source_decode, source_encode)


def test_bch_all_messages_and_minimum_distance():
    b = BCH31()
    words = b.encoder
    assert np.all(b.remainder(words) == 0)
    assert np.array_equal(words >> 15, np.arange(65536))
    weights = ((words[1:, None] >> np.arange(31)) & 1).sum(axis=1)
    assert weights.min() == 7


def test_every_error_pattern_up_to_three_bits():
    b = BCH31()
    masks = [0]
    for weight in range(1, 4):
        masks.extend(sum(1 << p for p in c) for c in combinations(range(31), weight))
    code = b.encoder[0xA531]
    r = np.asarray(masks, dtype=np.uint32) ^ code
    bits = ((r[:, None] >> np.arange(30,-1,-1)) & 1).astype(np.uint8).ravel()
    decoded, unresolved = b.decode(bits)
    decoded_words = decoded.reshape(-1,16) @ b.message_weights
    assert len(masks) == 4992
    assert np.all(decoded_words == 0xA531)
    assert not unresolved.any()


def test_independent_galois_implementation():
    galois = pytest.importorskip("galois")
    b, reference = BCH31(), galois.BCH(31,16)
    assert int(reference.generator_poly) == b.generator
    x = np.random.default_rng(42).integers(0,2,(128,16),dtype=np.uint8)
    actual, padding = b.encode(x.ravel())
    expected = np.asarray(reference.encode(galois.GF2(x)), dtype=np.uint8).ravel()
    assert padding == 0
    assert np.array_equal(actual, expected)
    received = expected.reshape(-1,31).copy()
    received[:, [2,13,25]] ^= 1
    ours, _ = b.decode(received.ravel())
    theirs = np.asarray(reference.decode(galois.GF2(received)),dtype=np.uint8).ravel()
    assert np.array_equal(ours, theirs)


def test_more_than_three_errors_can_miscorrect_without_failure_flag():
    b = BCH31()
    w = next(int(v) for v in b.encoder[1:] if int(v).bit_count() == 7)
    positions = [j for j in range(31) if (w >> j) & 1]
    r = sum(1 << j for j in positions[:4])
    bits = ((np.uint32(r) >> np.arange(30,-1,-1)) & 1).astype(np.uint8)
    decoded, unresolved = b.decode(bits)
    assert decoded.any()  # Wrong message although decoder found a <=3 correction.
    assert not unresolved.any()


@pytest.mark.parametrize("depth", [1,4,16,64])
def test_interleaver_inverse_and_noiseless_source(depth):
    rng = np.random.default_rng(7)
    x = rng.uniform(-.95,.95,40000)
    bits = source_encode(x)
    b = BCH31()
    code, pad = b.encode(bits,64)
    restored = deinterleave(interleave(code,depth),depth)
    assert np.array_equal(code,restored)
    decoded, failures = b.decode(restored)
    assert not failures.any()
    assert np.array_equal(bits,decoded[:len(bits)])
    assert np.array_equal(source_decode(bits), source_decode(decoded[:len(bits)]))
    assert pad >= 0


def test_known_burst_is_spread_across_codewords():
    b = BCH31()
    payload = np.zeros(16*16, dtype=np.uint8)
    code, _ = b.encode(payload,16)
    errors = np.zeros_like(code)
    errors[:31] = 1
    decoded, _ = b.decode(deinterleave(interleave(code,16)^errors,16))
    unprotected, _ = b.decode(code^errors)
    assert np.array_equal(decoded,payload)
    assert not np.array_equal(unprotected,payload)


def test_stationary_ge_mean_and_dependence():
    errors, stats = channel_errors(1000000,.02,32,np.random.default_rng(123))
    independent, _ = channel_errors(1000000,.02,0,np.random.default_rng(123))
    assert abs(errors.mean()-.02) < .003
    assert abs(stats["bad_occupancy"]-(.02-.001)/(.5-.001)) < .006
    joint_ge = np.mean(errors[:-1]*errors[1:])
    joint_bsc = np.mean(independent[:-1]*independent[1:])
    assert joint_ge > 5*joint_bsc
    assert stats["p_bg"] == 1/32


def test_fixed_quantizer_and_audio_reference():
    x = np.array([.5,.5,-.5,-.5,0.,0.])
    y = source_decode(source_encode(x))
    assert np.max(np.abs(x-y)) <= .5/127 + 1e-12
    ramp = np.arange(80000)/80000
    normalized = normalize_audio(ramp,16000)
    assert normalized.shape == (40000,)
    assert np.max(np.abs(normalized)) == pytest.approx(.95)
    metrics = audio_metrics(normalized,normalized,compute_stoi=False)
    assert metrics["mse"] == 0


def test_latency_units_and_reproducible_streams():
    assert block_latency(1) == (1.,0.,62000.)
    assert block_latency(64) == (64.,63.,62000.)
    assert seed_for(42,"clip",1) == seed_for(42,"clip",1)
    assert seed_for(42,"clip",1) != seed_for(42,"clip",2)


def test_dataset_preparation_disjoint_speakers(tmp_path):
    from prepare_data import prepare
    archive = tmp_path / "mock.tar.gz"
    with tarfile.open(archive,"w:gz") as tf:
        for speaker in range(100,106):
            t = np.arange(80000)/16000
            signal = .5*np.sin(2*np.pi*(200+speaker)*t)
            stream = io.BytesIO()
            sf.write(stream, signal,16000,format="FLAC")
            raw = stream.getvalue()
            info = tarfile.TarInfo(f"LibriSpeech/test-clean/{speaker}/1/{speaker}-1-0000.flac")
            info.size = len(raw)
            tf.addfile(info,io.BytesIO(raw))
    destination = tmp_path / "prepared"
    prepare(archive,destination,2,3)
    from speechlink.run import load_records
    pilot, analysis = load_records(destination,"pilot"), load_records(destination,"analysis")
    assert len(pilot)==2 and len(analysis)==3
    assert not {r["speaker_id"] for r in pilot} & {r["speaker_id"] for r in analysis}
