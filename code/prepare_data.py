"""Prepare disjoint-speaker pilot/analysis subsets from LibriSpeech test-clean.

python prepare_data.py --download
or: python prepare_data.py --archive /path/test-clean.tar.gz
No raw archive paths are extracted to disk. Only selected normalized WAVs are saved.
"""
import argparse
import csv
import hashlib
import io
from pathlib import Path
import tarfile
import urllib.request

import soundfile as sf
from speechlink.core import normalize_audio, seed_for


def digest(path, algorithm="sha256"):
    h = hashlib.new(algorithm)
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def download_archive(destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    checksum_text = urllib.request.urlopen(
        "https://www.openslr.org/resources/12/md5sum.txt", timeout=60).read().decode()
    expected = next(line.split()[0] for line in checksum_text.splitlines()
                    if line.split()[-1].lstrip("*").endswith("test-clean.tar.gz"))
    if not destination.exists():
        temporary = destination.with_suffix(destination.suffix + ".part")
        url = "https://www.openslr.org/resources/12/test-clean.tar.gz"
        print("Downloading LibriSpeech test-clean (~346 MB).", flush=True)
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as f:
            count = 0
            while True:
                block = response.read(4*1024*1024)
                if not block:
                    break
                f.write(block)
                count += len(block)
                if count % (32*1024*1024) == 0:
                    print(f"{count/1024**2:.0f} MiB", flush=True)
        temporary.replace(destination)
    if digest(destination, "md5") != expected:
        raise ValueError("Official archive checksum mismatch. Remove bad archive and download again.")
    return destination


def prepare(archive, output, pilot_clips=4, analysis_clips=20):
    archive, output = Path(archive), Path(output)
    if (output / "manifest.csv").exists():
        raise FileExistsError("Dataset already prepared. Use it, or choose another --out folder.")
    with tarfile.open(archive, "r:gz") as tf:
        speakers = sorted({Path(m.name).stem.split("-")[0] for m in tf.getmembers()
                           if m.isfile() and "/test-clean/" in m.name and m.name.endswith(".flac")})
    ranked = sorted(speakers, key=lambda s: seed_for(20261120, "speaker-selection", s))
    total = pilot_clips + analysis_clips
    if len(ranked) < total:
        raise ValueError("Not enough independent speakers in test-clean archive.")
    wanted = {s: "pilot" if i < pilot_clips else "analysis" for i, s in enumerate(ranked[:total])}
    selected = {}
    output.mkdir(parents=True, exist_ok=True)
    (output / "wav").mkdir(exist_ok=True)
    # First eligible utterance in archive order; no channel outcomes influence selection.
    with tarfile.open(archive, "r|gz") as tf:
        for m in tf:
            if not (m.isfile() and "/test-clean/" in m.name and m.name.endswith(".flac")):
                continue
            speaker = Path(m.name).stem.split("-")[0]
            if speaker not in wanted or speaker in selected:
                continue
            fileobj = tf.extractfile(m)
            raw = fileobj.read()
            audio, fs = sf.read(io.BytesIO(raw), dtype="float64")
            if len(audio) / fs < 5.0:
                continue
            x = normalize_audio(audio, fs)
            clip = Path(m.name).stem
            relative = "wav/" + clip + ".wav"
            sf.write(output / relative, x, 8000, subtype="FLOAT")
            selected[speaker] = {"clip_id": clip, "speaker_id": speaker, "split": wanted[speaker],
                                 "file_path": relative, "sha256": digest(output / relative),
                                 "original_member": m.name,
                                 "original_sha256": hashlib.sha256(raw).hexdigest()}
            print(wanted[speaker], clip, flush=True)
            if len(selected) == total:
                break
    if len(selected) != total:
        raise ValueError("Some selected speakers have no eligible >=5s utterance; inspect data.")
    records = [selected[s] for s in ranked[:total]]
    with (output / "manifest.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    import json
    (output / "dataset_info.json").write_text(json.dumps({
        "corpus": "LibriSpeech test-clean", "license": "CC BY 4.0",
        "source": "https://www.openslr.org/12/", "archive_sha256": digest(archive),
        "selection_seed": 20261120, "pilot_speakers": pilot_clips,
        "analysis_speakers": analysis_clips, "selection": "hash-ranked speakers; first >=5s utterance in archive order",
        "processing": "resample 8kHz; center 5s crop; DC removal; peak normalize to .95"}, indent=2))
    print("Prepared:", output / "manifest.csv", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--download", action="store_true")
    p.add_argument("--archive", default="downloads/test-clean.tar.gz")
    p.add_argument("--out", default="data")
    p.add_argument("--pilot-clips", type=int, default=4)
    p.add_argument("--analysis-clips", type=int, default=20)
    args = p.parse_args()
    archive_path = download_archive(args.archive) if args.download else Path(args.archive)
    prepare(archive_path, args.out, args.pilot_clips, args.analysis_clips)
