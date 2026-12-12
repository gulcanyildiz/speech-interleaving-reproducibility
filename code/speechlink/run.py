"""CLI: python -m speechlink.run --mode demo|pilot|analysis ..."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import platform
import time
import importlib.metadata

import numpy as np
import soundfile as sf

from .core import (BCH31, audio_metrics, block_latency, channel_errors,
                   deinterleave, interleave, seed_for, source_decode, source_encode)

BASE_SEED = 20261120
PROFILES = {
    "demo": {"repeats": 2, "bers": [.01, .05], "bad_means": [0, 16, 64]},
    "pilot": {"repeats": 2, "bers": [.01, .05], "bad_means": [0, 16, 64]},
    "analysis": {"repeats": 20, "bers": [.005, .01, .02, .05], "bad_means": [0, 4, 16, 64]},
}
DEPTHS = [1, 4, 16, 64]


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_records(data_dir, split):
    root = Path(data_dir)
    manifest = root / "manifest.csv"
    if not manifest.exists():
        raise FileNotFoundError("Run prepare_data.py first: missing manifest.csv")
    with manifest.open(newline="", encoding="utf-8") as f:
        records = [r for r in csv.DictReader(f) if r["split"] == split]
    if not records:
        raise ValueError("No recordings in requested split: " + split)
    for r in records:
        path = root / r["file_path"]
        if file_sha(path) != r["sha256"]:
            raise ValueError("Audio differs from manifest: " + str(path))
        x, fs = sf.read(path, dtype="float64")
        if fs != 8000 or x.ndim != 1 or len(x) != 40000:
            raise ValueError("Prepared files must be mono, 8kHz, exactly 5 seconds.")
        if not np.isfinite(x).all() or np.max(np.abs(x)) > 1.000001:
            raise ValueError("Invalid prepared waveform.")
        r["audio"] = x
    speakers = [r["speaker_id"] for r in records]
    if len(speakers) != len(set(speakers)):
        raise ValueError("v0.1 requires one clip per independent speaker.")
    return records


def synthetic_records():
    """Deterministic NON-SPEECH test signals. Never publication evidence."""
    t = np.arange(40000) / 8000
    result = []
    for i in range(2):
        x = (.5*np.sin(2*np.pi*(180+70*i)*t) + .2*np.sin(2*np.pi*510*t))
        x *= (.6 + .4*np.sin(2*np.pi*2.3*t))
        x *= .95 / np.max(np.abs(x))
        result.append({"clip_id": "SYNTHETIC_" + str(i), "speaker_id": "NONE_"+str(i),
                       "split": "demo", "sha256": hashlib.sha256(x.tobytes()).hexdigest(),
                       "audio": x})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=PROFILES, default="demo")
    parser.add_argument("--data", default="data")
    parser.add_argument("--out", default="results/demo")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    demo = args.mode == "demo"
    records = synthetic_records() if demo else load_records(args.data, args.mode)
    code_hash = hashlib.sha256(b"".join((Path(__file__).parent / f).read_bytes()
                                      for f in ["core.py", "run.py"])).hexdigest()
    config = {"protocol": "OMUJEST-INTERLEAVING-v0.1", "mode": args.mode,
              "publication_data": not demo, "seed": BASE_SEED, "depths": DEPTHS,
              "fs": 8000, "seconds": 5, "code": "BCH(31,16,7),t=3,g=0x8faf",
              "source": "Haar-L1 approximation only, signed-8 fixed quantizer",
              "p_good": .001, "p_bad": .5, "code_sha256": code_hash,
              **PROFILES[args.mode],
              "inputs": [{k: r[k] for k in ["clip_id", "speaker_id", "sha256"]} for r in records]}
    config_text = json.dumps(config, indent=2, sort_keys=True)
    config_path = out / "config.json"
    if config_path.exists() and config_path.read_text() != config_text:
        raise ValueError("Output folder belongs to different code/data/config; choose a new --out.")
    config_path.write_text(config_text, encoding="utf-8")
    if not (out / "environment.json").exists():
        (out / "environment.json").write_text(json.dumps({"python": platform.python_version(),
            "packages": {p: importlib.metadata.version(p) for p in
                         ["numpy", "scipy", "soundfile", "pystoi", "matplotlib"]}}, indent=2))
    rows_path = out / "trials.csv"
    key_names = ["clip_id", "repeat", "target_ber", "bad_mean", "depth"]
    done = set()
    if rows_path.exists():
        with rows_path.open(newline="") as f:
            for row in csv.DictReader(f):
                if not all(row.get(k) is not None for k in key_names + ["channel_mse"]):
                    raise ValueError("Incomplete CSV row after interruption; repair/remove final partial row.")
                done.add(tuple(row[k] for k in key_names))
    bch = BCH31()
    prepared = []
    clean_rows = []
    for record in records:
        bits = source_encode(record["audio"])
        encoded, pad = bch.encode(bits, block_multiple=math.lcm(*DEPTHS))
        clean = source_decode(bits)
        clean_rows.append({"clip_id": record["clip_id"], "speaker_id": record["speaker_id"],
                           **audio_metrics(record["audio"], clean, compute_stoi=not demo)})
        prepared.append((record, bits, encoded, pad, clean))
    with (out / "source_only.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(clean_rows[0]))
        writer.writeheader()
        writer.writerows(clean_rows)
    total = len(records)*config["repeats"]*len(config["bers"])*len(config["bad_means"])*len(DEPTHS)
    print(f"{args.mode}: {len(records)} clips, {total} rows; {len(done)} already saved.", flush=True)
    if demo:
        print("SYNTHETIC TECHNICAL DEMO ONLY. STOI disabled; not research results.", flush=True)
    started = time.perf_counter()
    count = len(done)
    with rows_path.open("a", newline="") as stream:
        writer = None
        for record, bits, encoded, pad, clean in prepared:
            for repeat in range(config["repeats"]):
                for target in config["bers"]:
                    for bad_mean in config["bad_means"]:
                        keys = [(record["clip_id"], str(repeat), str(target), str(bad_mean), str(d)) for d in DEPTHS]
                        if all(key in done for key in keys):
                            continue
                        rng = np.random.default_rng(seed_for(BASE_SEED, args.mode, record["clip_id"],
                                                             repeat, target, bad_mean, "channel"))
                        errors, state_stats = channel_errors(len(encoded), target, bad_mean, rng)
                        # Identical transmitted error locations for ALL depths in this trial.
                        for depth, key in zip(DEPTHS, keys):
                            if key in done:
                                continue
                            received = interleave(encoded, depth) ^ errors
                            decoded_all, unresolved = bch.decode(deinterleave(received, depth))
                            decoded = decoded_all[:len(bits)]
                            recovered = source_decode(decoded)
                            valid_words = math.ceil(len(bits) / bch.k)
                            true_padded = np.pad(bits, (0, (-len(bits)) % bch.k))
                            word_errors = (decoded_all[:len(true_padded)] != true_padded).reshape(-1, bch.k).any(axis=1)
                            delay, extra_delay, line_bps = block_latency(depth)
                            row = {"clip_id": record["clip_id"], "speaker_id": record["speaker_id"],
                                   "repeat": repeat, "target_ber": target, "bad_mean": bad_mean,
                                   "channel": "BSC" if bad_mean == 0 else "GE", "depth": depth,
                                   "raw_ber": float(errors.mean()), "coded_bits": len(encoded),
                                   "payload_bits": len(bits), "padding_bits": pad,
                                   "decoded_ber": float(np.mean(decoded != bits)),
                                   "payload_word_error_rate": float(word_errors.mean()),
                                   "decoder_unresolved_rate": float(unresolved[:valid_words].mean()),
                                   "block_wait_model_ms": delay, "extra_wait_model_ms": extra_delay,
                                   "line_bps": line_bps, **state_stats,
                                   **audio_metrics(record["audio"], recovered, compute_stoi=not demo),
                                   "channel_mse": float(np.mean((clean - recovered)**2))}
                            if writer is None:
                                writer = csv.DictWriter(stream, fieldnames=list(row))
                                if rows_path.stat().st_size == 0:
                                    writer.writeheader()
                            writer.writerow(row)
                            count += 1
                            done.add(key)
                        stream.flush()
                        if count % 32 == 0 or count == total:
                            print(f"{count}/{total}; this session {time.perf_counter()-started:.1f}s", flush=True)
    print("Saved:", rows_path, flush=True)


if __name__ == "__main__":
    main()
