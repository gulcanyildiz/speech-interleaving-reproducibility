"""Audit peak-normalized inputs for Reviewer 1, Comment 1.

Usage:
  python analyze_R1_C1.py --source /path/extracted_S1 --out analysis

The source directory must contain data/manifest.csv, data/wav/ and the original
code/speechlink/core.py. Original speechlink source functions are used directly.
The retained-frame RMS diagnostic is not ITU-T P.56 active speech level or LUFS.
"""
import argparse
import csv
import hashlib
import json
import platform
from pathlib import Path
import sys

import numpy as np
import soundfile as sf

def describe(values):
    x = np.asarray(values, dtype=float)
    return {'min': float(x.min()), 'median': float(np.median(x)),
            'max': float(x.max()), 'mean': float(x.mean())}

def mask_for(x):
    energy = np.sum(x.reshape(-1, 160)**2, axis=1)
    return energy > max(1e-12, float(energy.max()) * 1e-4), energy

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args();args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source / 'code'))
    from speechlink.core import source_encode, source_decode
    with (args.source / 'data/manifest.csv').open(newline='') as f:
        records = [r for r in csv.DictReader(f) if r['split'] == 'analysis']
    assert len(records) == 20 and len({r['speaker_id'] for r in records}) == 20
    rows = []
    for record in records:
        path = args.source / 'data' / record['file_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest() == record['sha256']
        x, fs = sf.read(path, dtype='float64')
        assert fs == 8000 and x.shape == (40000,) and np.isfinite(x).all()
        active, energy = mask_for(x)
        selected = x.reshape(-1, 160)[active].reshape(-1)
        peak = float(np.max(np.abs(x)));rms = float(np.sqrt(np.mean(x*x)))
        retained_rms = float(np.sqrt(np.mean(selected*selected)))
        approximation = (x[0::2] + x[1::2]) / np.sqrt(2)
        raw_q = np.rint(127 * approximation / np.sqrt(2))
        q = np.clip(raw_q, -127, 127).astype(np.int8)
        bits = source_encode(x)
        assert np.array_equal(q, np.packbits(bits, bitorder='big').view(np.int8))
        x0 = source_decode(bits)
        haar_only = np.repeat((x[0::2] + x[1::2]) / 2, 2)
        haar_mse = float(np.mean((x - haar_only)**2))
        quant_mse = float(np.mean((haar_only - x0)**2))
        source_mse = float(np.mean((x - x0)**2))
        assert np.isclose(source_mse, haar_mse + quant_mse, rtol=1e-12, atol=1e-18)
        invariant = all(np.array_equal(active, mask_for(x * gain)[0])
                        for gain in [.1, .5, 2., 10.])
        rows.append({
            'clip_id': record['clip_id'], 'speaker_id': record['speaker_id'],
            'prepared_sha256': record['sha256'], 'peak': peak, 'rms': rms,
            'rms_dbfs': float(20*np.log10(rms)),
            'retained_frame_rms': retained_rms,
            'retained_frame_rms_dbfs': float(20*np.log10(retained_rms)),
            'crest_factor_db': float(20*np.log10(peak/rms)),
            'active_frame_count': int(active.sum()), 'total_frame_count': len(active),
            'active_frame_pct': float(100*active.mean()),
            'quantizer_min': int(q.min()), 'quantizer_max': int(q.max()),
            'occupied_quantizer_levels': int(len(np.unique(q))),
            'occupied_quantizer_levels_pct': float(100*len(np.unique(q))/255),
            'quantizer_span_pct': float(100*(int(q.max())-int(q.min())+1)/255),
            'quantizer_abs_p99': float(np.quantile(np.abs(q.astype(float)), .99)),
            'quantizer_abs_p99_pct': float(100*np.quantile(np.abs(q.astype(float)), .99)/127),
            'quantizer_zero_pct': float(100*np.mean(q == 0)),
            'overloaded_coefficient_count': int(np.sum((raw_q < -127)|(raw_q > 127))),
            'haar_only_mse': haar_mse, 'quantization_only_mse': quant_mse,
            'source_only_mse': source_mse,
            'quantization_only_snr_db': float(10*np.log10(np.mean(haar_only**2)/quant_mse)),
            'quantization_share_source_mse_pct': float(100*quant_mse/source_mse),
            'relative_activity_mask_gain_invariant': invariant})
    with (args.out / 'per_speaker_R1_C1.csv').open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    columns = [k for k in rows[0] if k not in ['clip_id','speaker_id','prepared_sha256',
                                            'relative_activity_mask_gain_invariant']]
    summary = {'speaker_count': len(rows), 'unique_speech_seconds': 100,
        'all_input_hashes_verified': True,
        'statistics': {k: describe([r[k] for r in rows]) for k in columns},
        'pooled_quantization_share_source_mse_pct': float(100*sum(r['quantization_only_mse'] for r in rows)/sum(r['source_only_mse'] for r in rows)),
        'all_relative_activity_masks_gain_invariant': all(r['relative_activity_mask_gain_invariant'] for r in rows),
        'gains_checked': [.1,.5,2.,10.],
        'total_overloaded_coefficients': sum(r['overloaded_coefficient_count'] for r in rows),
        'coefficient_count': len(rows)*20000,
        'definitions': {
            'rms_dbfs': '20 log10(full-segment RMS), relative to sample amplitude 1; not integrated loudness',
            'retained_frame_rms_dbfs': '20 log10(RMS of samples in 20 ms frames retained by the original SegSNR activity rule); not ITU-T P.56 ASL',
            'crest_factor_db': '20 log10(peak amplitude / full-segment RMS)',
            'occupied_quantizer_levels_pct': '100 times number of distinct encoded integer values / 255; encoder values run from -127 to 127',
            'quantizer_abs_p99_pct': '99th percentile of absolute encoded integer magnitude, divided by 127 and multiplied by 100',
            'quantization_only_snr_db': '10 log10(mean(haar_only squared) / mean((haar_only - quantized_noiseless) squared))',
            'quantization_share_source_mse_pct': '100 quantization-only MSE / full source-only MSE; Haar projection and quantization errors are orthogonal for this transform'},
        'scope': 'Descriptive source-input audit. No P.56 or BS.1770 normalization was performed, and no channel results were changed.',
        'environment': {'python': platform.python_version(),'numpy': np.__version__,
                        'soundfile': sf.__version__, 'libsndfile': sf.__libsndfile_version__}}
    (args.out / 'summary_R1_C1.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))

if __name__ == '__main__':main()
