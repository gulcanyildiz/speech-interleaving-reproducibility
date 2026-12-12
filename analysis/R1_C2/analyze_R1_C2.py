"""Replay the existing GE-16, p=.01 trials; no new channel realizations.

python analyze_R1_C2.py --source ../R1_C1_revision/source --out analysis
"""
import argparse
import csv
import hashlib
import io
import json
import platform
import sys
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import soundfile as sf


def write_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ge_weight_distribution(depth, n, p, length, pg, pb):
    """Exact stationary weight distribution of one deinterleaved codeword.

    Consecutive bits of a row are D transmitted intervals apart, hence P**D.
    Emit the first bit from the stationary state, then transition and emit.
    """
    pi = (p-pg)/(pb-pg)
    bg = 1/length
    gb = pi*bg/(1-pi)
    transition = np.linalg.matrix_power(np.array([[1-gb, gb], [bg, 1-bg]]), depth)
    emission = np.array([pg, pb])
    joint = np.zeros((n+1, 2))
    joint[0] = np.array([1-pi, pi])*(1-emission)
    joint[1] = np.array([1-pi, pi])*emission
    for _ in range(1, n):
        before = joint @ transition
        joint = before*(1-emission)
        joint[1:] += before[:-1]*emission
    assert np.isclose(joint.sum(), 1, atol=1e-12)
    weights = np.arange(n+1)
    distribution = joint.sum(axis=1)
    assert np.isclose(distribution @ weights, n*p, atol=1e-12)
    return distribution


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source/'code'))
    from speechlink.core import BCH31, source_encode, seed_for, channel_errors, deinterleave, interleave
    config_path = args.source/'data/main_config.json'
    config = json.loads(config_path.read_text())
    code_digest = hashlib.sha256(b''.join((args.source/'code/speechlink'/name).read_bytes()
                                        for name in ['core.py', 'run.py'])).hexdigest()
    assert code_digest == config['code_sha256']
    with ZipFile(args.source/'data/main_results.zip') as archive:
        trial_bytes = archive.read('results/trials.csv')
        original = list(csv.DictReader(io.StringIO(trial_bytes.decode())))
    assert len(original) == 25600
    selected = [r for r in original if float(r['target_ber']) == .01 and int(r['bad_mean']) == 16]
    assert len(selected) == 1600
    lookup = {(r['clip_id'], int(r['repeat']), int(r['depth'])): r for r in selected}
    with (args.source/'data/manifest.csv').open() as stream:
        records = [r for r in csv.DictReader(stream) if r['split'] == 'analysis']
    assert len(records) == 20
    bch = BCH31()
    rows = []
    histograms = {d: np.zeros(32, dtype=np.int64) for d in config['depths']}
    max_difference = dict.fromkeys(['raw_ber', 'decoded_ber', 'payload_word_error_rate',
                                   'decoder_unresolved_rate'], 0.)
    for record in records:
        wav = args.source/'data'/record['file_path']
        assert hashlib.sha256(wav.read_bytes()).hexdigest() == record['sha256']
        audio, fs = sf.read(wav, dtype='float64')
        assert fs == 8000 and audio.shape == (40000,)
        bits = source_encode(audio)
        encoded, pad = bch.encode(bits, block_multiple=64)
        assert (len(bits), len(encoded), pad) == (160000, 311488, 768)
        for repeat in range(config['repeats']):
            rng = np.random.default_rng(seed_for(config['seed'], config['mode'], record['clip_id'],
                                                 repeat, .01, 16, 'channel'))
            errors, _ = channel_errors(len(encoded), .01, 16, rng,
                                       p_good=config['p_good'], p_bad=config['p_bad'])
            for depth in config['depths']:
                weights = deinterleave(errors, depth).reshape(-1, 31)[:10000].sum(axis=1)
                histograms[depth] += np.bincount(weights.astype(int), minlength=32)
                received = interleave(encoded, depth) ^ errors
                decoded, unresolved = bch.decode(deinterleave(received, depth))
                payload_errors = decoded[:len(bits)] != bits
                word_errors = payload_errors.reshape(-1, 16).any(axis=1)
                assert not word_errors[weights <= 3].any()
                row = dict(clip_id=record['clip_id'], speaker_id=record['speaker_id'],
                           repeat=repeat, depth=depth, valid_codewords=10000,
                           raw_ber=float(errors.mean()), predecode_mean_errors=float(weights.mean()),
                           codewords_above_t=int((weights > 3).sum()),
                           codewords_above_t_rate=float((weights > 3).mean()),
                           decoded_payload_bit_errors=int(payload_errors.sum()),
                           decoded_ber=float(payload_errors.mean()),
                           payload_word_errors=int(word_errors.sum()),
                           payload_word_error_rate=float(word_errors.mean()),
                           decoder_unresolved_rate=float(unresolved[:10000].mean()))
                source = lookup[(record['clip_id'], repeat, depth)]
                for metric in max_difference:
                    difference = abs(row[metric]-float(source[metric]))
                    max_difference[metric] = max(max_difference[metric], difference)
                    assert difference < 1e-14, (metric, row, source)
                rows.append(row)
        print(f"Verified {record['clip_id']}: {len(rows)}/1600 rows", flush=True)
    totals = []
    for depth in config['depths']:
        group = [r for r in rows if r['depth'] == depth]
        distribution = ge_weight_distribution(depth, 31, .01, 16, .001, .5)
        totals.append(dict(depth=depth, trials=len(group), valid_codewords=sum(r['valid_codewords'] for r in group),
                           predecode_mean_errors=float(np.mean([r['predecode_mean_errors'] for r in group])),
                           expected_predecode_mean_errors=31*.01,
                           codewords_above_t=sum(r['codewords_above_t'] for r in group),
                           codewords_above_t_rate=float(np.mean([r['codewords_above_t_rate'] for r in group])),
                           exact_ge_probability_above_t=float(distribution[4:].sum()),
                           decoded_payload_bit_errors=sum(r['decoded_payload_bit_errors'] for r in group),
                           decoded_ber=float(np.mean([r['decoded_ber'] for r in group])),
                           payload_word_errors=sum(r['payload_word_errors'] for r in group),
                           payload_word_error_rate=float(np.mean([r['payload_word_error_rate'] for r in group])),
                           decoder_unresolved_rate=float(np.mean([r['decoder_unresolved_rate'] for r in group]))))
    initial, final = totals[0], totals[-1]
    summary = dict(scope='Existing target raw BER .01, GE mean bad-state duration 16, all four depths',
                   original_trial_rows=25600, replayed_rows=len(rows), new_channel_realizations=0,
                   original_code_sha256=code_digest, original_trials_sha256=hashlib.sha256(trial_bytes).hexdigest(),
                   original_config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
                   all_twenty_input_hashes_verified=True, max_replay_difference=max_difference,
                   all_weight_at_most_three_words_have_correct_payload=True, summaries=totals,
                   relative_ber_reduction_pct=100*(1-final['decoded_ber']/initial['decoded_ber']),
                   absolute_ber_decrease=initial['decoded_ber']-final['decoded_ber'],
                   absolute_ber_percentage_point_decrease=100*(initial['decoded_ber']-final['decoded_ber']),
                   relative_payload_word_error_reduction_pct=100*(1-final['payload_word_error_rate']/initial['payload_word_error_rate']),
                   definitions=dict(payload_word='One valid 16-bit message word, not a packet',
                       predecode_denominator='4,000,000 valid codewords per depth; 48 all-padding codewords per trial excluded',
                       isolated_bad_run='L is a mean, b is a realized run length; E[X_j|b,j]=p_B*m_j(b)',
                       exact_ge_probability='Stationary two-state emission recursion using transition matrix P^D between consecutive row bits'),
                   environment=dict(python=platform.python_version(), numpy=np.__version__))
    write_csv(args.out/'trial_diagnostics_R1_C2.csv', rows)
    write_csv(args.out/'depth_summary_R1_C2.csv', totals)
    histogram_rows = [dict(depth=d, predecode_errors=w, codewords=int(histograms[d][w]))
                      for d in config['depths'] for w in range(32)]
    write_csv(args.out/'predecode_error_histogram_R1_C2.csv', histogram_rows)
    (args.out/'summary_R1_C2.json').write_text(json.dumps(summary, indent=2)+'\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
