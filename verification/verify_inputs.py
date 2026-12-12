"""Rebuild the original 24 speech inputs and check their recorded identities.

Run from the supplementary package root after installing code/requirements.txt:
python verification/verify_inputs.py --archive /path/test-clean.tar.gz \
    --out reconstructed_inputs --report verification_recomputed

The archive must be the original OpenSLR test-clean release, not a repacked copy.
libsndfile writes a creation timestamp into floating-point WAV PEAK chunks.
That header field is restored against the original recorded SHA-256; the audio
sample bytes are never modified. Both the restoration and its hash proof are
reported explicitly.
"""
import argparse
import csv
import datetime
import hashlib
import json
import platform
from pathlib import Path
import sys
import struct
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'code' / 'prepare_data.py').exists():
    ROOT = Path(__file__).resolve().parent / 'working'
sys.path.insert(0, str(ROOT / 'code'))
from prepare_data import prepare, digest, download_archive
import numpy as np
import scipy
import soundfile as sf

def restore_recorded_wav_header(path, expected_sha256, center_timestamp):
    """Restore only the PEAK timestamp, accepting a match only by full-file SHA."""
    before = path.read_bytes()
    if hashlib.sha256(before).hexdigest() == expected_sha256:
        return {'restored': False, 'sample_data_unchanged': True}
    if before[:4] != b'RIFF' or before[8:12] != b'WAVE':
        raise ValueError('Expected a RIFF WAV file.')
    pos, offset = 12, None
    while pos + 8 <= len(before):
        kind, length = before[pos:pos+4], struct.unpack('<I', before[pos+4:pos+8])[0]
        if kind == b'PEAK' and length >= 8:
            offset = pos + 12
            break
        pos += 8 + length + (length % 2)
    if offset is None:
        raise ValueError('WAV differs and has no PEAK timestamp to restore.')
    original_prefix = hashlib.sha256(before[:offset]); suffix = before[offset+4:]
    # The archive member time is the original preparation completion time.
    for stamp in range(center_timestamp - 600, center_timestamp + 11):
        candidate = original_prefix.copy()
        candidate.update(struct.pack('<I', stamp)); candidate.update(suffix)
        if candidate.hexdigest() == expected_sha256:
            after = before[:offset] + struct.pack('<I', stamp) + suffix
            assert before[:offset] == after[:offset] and before[offset+4:] == after[offset+4:]
            path.write_bytes(after)
            return {'restored': True, 'sample_data_unchanged': True,
                    'header_timestamp_before': struct.unpack('<I', before[offset:offset+4])[0],
                    'header_timestamp_restored': stamp, 'timestamp_byte_offset': offset}
    raise ValueError('No full-file SHA match after timestamp restoration; audio or other bytes differ.')

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', default='downloads/test-clean.tar.gz')
    parser.add_argument('--download', action='store_true', help='Download and verify the official archive if needed.')
    parser.add_argument('--out', required=True)
    parser.add_argument('--report', required=True)
    args = parser.parse_args()
    archive, out, report = map(Path, (args.archive, args.out, args.report))
    report.mkdir(parents=True, exist_ok=True)
    if args.download:
        download_archive(archive)
    md5 = digest(archive, 'md5')
    expected_md5 = '32fa31d27d2e1cad72775fee3f4849a9'
    if md5 != expected_md5:
        raise ValueError('Archive does not match the official OpenSLR MD5.')
    prepare(archive, out)
    with (ROOT / 'data' / 'selected_input_manifest.csv').open(newline='') as f:
        expected = list(csv.DictReader(f))
    with (out / 'manifest.csv').open(newline='') as f:
        actual = list(csv.DictReader(f))
    with zipfile.ZipFile(ROOT / 'data' / 'main_results.zip') as z:
        center_timestamp = int(datetime.datetime(*z.getinfo('data/manifest.csv').date_time,
            tzinfo=datetime.timezone.utc).timestamp())
    expected_by_id = {r['clip_id']: r for r in expected}
    restorations = {}
    for row in actual:
        path = out / row['file_path']
        restorations[row['clip_id']] = restore_recorded_wav_header(
            path, expected_by_id[row['clip_id']]['sha256'], center_timestamp)
        row['sha256'] = digest(path)
    with (out / 'manifest.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(actual[0]))
        writer.writeheader(); writer.writerows(actual)
    actual_by_id = {r['clip_id']: r for r in actual}
    comparisons = []
    keys = ['clip_id', 'speaker_id', 'split', 'file_path', 'sha256',
            'original_member', 'original_sha256']
    for ref in expected:
        got = actual_by_id.get(ref['clip_id'], {})
        path = out / got.get('file_path', '__missing__')
        if path.is_file():
            x, fs = sf.read(path, dtype='float64')
            shape_ok = x.ndim == 1 and len(x) == 40000 and fs == 8000
        else:
            shape_ok = False
        row = {'clip_id': ref['clip_id'], 'split': ref['split'],
               'expected_original_sha256': ref['original_sha256'],
               'actual_original_sha256': got.get('original_sha256', ''),
               'expected_prepared_sha256': ref['sha256'],
               'actual_prepared_sha256': got.get('sha256', ''),
               'metadata_match': all(ref[k] == got.get(k) for k in keys),
               'waveform_shape_valid': shape_ok,
               'peak_header_timestamp_restored': restorations[ref['clip_id']]['restored'],
               'audio_sample_bytes_unchanged_during_restoration':
                   restorations[ref['clip_id']]['sample_data_unchanged']}
        comparisons.append(row)
    success = len(expected) == len(actual) == 24 and all(
        r['metadata_match'] and r['waveform_shape_valid'] for r in comparisons)
    with (report / 'input_hash_comparison.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(comparisons[0]))
        writer.writeheader(); writer.writerows(comparisons)
    summary = {
        'source_url': 'https://www.openslr.org/resources/12/test-clean.tar.gz',
        'official_checksum_url': 'https://www.openslr.org/resources/12/md5sum.txt',
        'expected_md5': expected_md5, 'actual_md5': md5,
        'archive_sha256': digest(archive),
        'archive_sha256_matches_original_run': digest(archive) ==
            '39fde525e59672dc6d1551919b1478f724438a95aa55f874b576be21967e6c23',
        'expected_inputs': len(expected), 'reconstructed_inputs': len(actual),
        'main_inputs': sum(r['split'] == 'analysis' for r in actual),
        'pilot_inputs': sum(r['split'] == 'pilot' for r in actual),
        'original_file_hash_matches': sum(r['expected_original_sha256'] ==
            r['actual_original_sha256'] for r in comparisons),
        'prepared_file_hash_matches': sum(r['expected_prepared_sha256'] ==
            r['actual_prepared_sha256'] for r in comparisons),
        'selection_and_preprocessing_match': success,
        'wav_header_timestamp_restorations': restorations,
        'wav_header_note': 'Only the PEAK creation timestamp was restored against the original full-file SHA-256; audio sample bytes were unchanged.',
        'environment': {'python': platform.python_version(),
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'soundfile': sf.__version__, 'libsndfile': sf.__libsndfile_version__}}
    (report / 'input_verification.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2), flush=True)
    if not success:
        raise AssertionError('Reconstructed inputs differ; inspect input_hash_comparison.csv.')

if __name__ == '__main__':
    main()
