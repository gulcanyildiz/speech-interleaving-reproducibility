"""Replay a declared subset of saved trials from verified prepared speech inputs.

This is a numerical spot check, not a replacement of the original main results.
All 64 settings for the first main speaker and all 20 speakers at target BER
0.01 are checked for repeat 0 (368 distinct trial rows); all 20 source-only
references are also recalculated. The other 25,232 saved trial rows are not
replayed by this check.
"""
import argparse
from collections import defaultdict
import csv
import hashlib
import io
import json
import math
from pathlib import Path
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if not (ROOT / 'code' / 'speechlink').exists():
    ROOT = Path(__file__).resolve().parent / 'working'
sys.path.insert(0, str(ROOT / 'code'))
import numpy as np
from speechlink.core import (BCH31, audio_metrics, block_latency, channel_errors,
    deinterleave, interleave, seed_for, source_decode, source_encode)
from speechlink.run import load_records

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', required=True)
    p.add_argument('--results', required=True)
    p.add_argument('--report', required=True)
    args = p.parse_args()
    report = Path(args.report); report.mkdir(parents=True, exist_ok=True)
    records = load_records(args.data, 'analysis')
    with zipfile.ZipFile(args.results) as z:
        trials = list(csv.DictReader(io.StringIO(z.read('results/trials.csv').decode())))
        sources = list(csv.DictReader(io.StringIO(z.read('results/source_only.csv').decode())))
        config = json.loads(z.read('results/config.json'))
    actual_code_sha = hashlib.sha256(b''.join((ROOT / 'code' / 'speechlink' / name).read_bytes()
        for name in ['core.py', 'run.py'])).hexdigest()
    assert actual_code_sha == config['code_sha256'], 'Scientific simulation code changed.'
    chosen = [r for r in trials if int(r['repeat']) == 0 and
        (float(r['target_ber']) == .01 or r['clip_id'] == records[0]['clip_id'])]
    groups = defaultdict(list)
    for row in chosen:
        groups[(row['clip_id'], int(row['repeat']), float(row['target_ber']),
            int(row['bad_mean']))].append(row)
    by_clip = {r['clip_id']: r for r in records}
    by_source = {r['clip_id']: r for r in sources}
    bch = BCH31(); prepared = {}; discrepancies = []; detail = []
    maxima = defaultdict(float)
    def compare(kind, key, saved, calculated):
        for name, value in calculated.items():
            old = float(saved[name]); delta = abs(old - float(value))
            maxima[name] = max(maxima[name], delta)
            ok = math.isclose(old, float(value), rel_tol=1e-10, abs_tol=1e-10)
            if not ok: discrepancies.append({'kind': kind, 'key': key,
                'metric': name, 'saved': old, 'recomputed': float(value), 'difference': delta})
        detail.append({'kind': kind, 'key': key, 'pass':
            all(math.isclose(float(saved[n]), float(v), rel_tol=1e-10, abs_tol=1e-10)
                for n, v in calculated.items())})
    for record in records:
        bits = source_encode(record['audio'])
        encoded, pad = bch.encode(bits, block_multiple=64)
        clean = source_decode(bits)
        prepared[record['clip_id']] = bits, encoded, pad, clean
        compare('source_only', record['clip_id'], by_source[record['clip_id']],
            audio_metrics(record['audio'], clean))
    for number, ((clip, repeat, target, bad_mean), rows) in enumerate(groups.items(), 1):
        record = by_clip[clip]; bits, encoded, pad, clean = prepared[clip]
        rng = np.random.default_rng(seed_for(20261120, 'analysis', clip,
            repeat, target, bad_mean, 'channel'))
        errors, state_stats = channel_errors(len(encoded), target, bad_mean, rng)
        for saved in rows:
            depth = int(saved['depth'])
            received = interleave(encoded, depth) ^ errors
            decoded_all, unresolved = bch.decode(deinterleave(received, depth))
            decoded = decoded_all[:len(bits)]; recovered = source_decode(decoded)
            valid_words = math.ceil(len(bits) / bch.k)
            true_padded = np.pad(bits, (0, (-len(bits)) % bch.k))
            word_errors = (decoded_all[:len(true_padded)] != true_padded).reshape(-1, bch.k).any(axis=1)
            delay, extra, line_bps = block_latency(depth)
            values = {'raw_ber': float(errors.mean()), 'coded_bits': len(encoded),
                'payload_bits': len(bits), 'padding_bits': pad,
                'decoded_ber': float(np.mean(decoded != bits)),
                'payload_word_error_rate': float(word_errors.mean()),
                'decoder_unresolved_rate': float(unresolved[:valid_words].mean()),
                'block_wait_model_ms': delay, 'extra_wait_model_ms': extra,
                'line_bps': line_bps, **state_stats,
                **audio_metrics(record['audio'], recovered),
                'channel_mse': float(np.mean((clean - recovered)**2))}
            key = f'{clip}|{repeat}|{target}|{bad_mean}|{depth}'
            compare('trial', key, saved, values)
        if number % 10 == 0:
            print(f'Replayed {number}/{len(groups)} channel realizations.', flush=True)
    summary = {'original_main_trial_rows': len(trials),
        'replayed_trial_rows': len(chosen), 'replayed_source_only_rows': len(records),
        'selection': 'repeat 0: all 64 settings for first main speaker; all 20 main speakers at target BER .01',
        'unreplayed_trial_rows': len(trials)-len(chosen),
        'absolute_tolerance': 1e-10, 'relative_tolerance': 1e-10,
        'core_and_run_code_sha256': actual_code_sha,
        'code_hash_matches_original_run': True,
        'maximum_absolute_difference_by_metric': dict(maxima),
        'mismatch_count': len(discrepancies), 'all_checked_values_match': not discrepancies,
        'mismatches': discrepancies}
    (report / 'numerical_replay.json').write_text(json.dumps(summary, indent=2))
    with (report / 'replayed_rows.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]));writer.writeheader();writer.writerows(detail)
    print(json.dumps(summary, indent=2), flush=True)
    assert not discrepancies, 'Replayed values differ from saved results.'

if __name__ == '__main__':
    main()
