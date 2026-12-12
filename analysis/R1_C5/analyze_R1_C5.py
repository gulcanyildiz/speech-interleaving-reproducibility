"""Verify R1 C5 timing arithmetic and STOI resampling/band diagnostics.

No source inputs, channel trials or production simulation functions are changed.
Usage: python analyze_R1_C5.py --source /path/to/S1 --out analysis
"""
import argparse
import csv
import hashlib
import importlib
import inspect
import json
import platform
from pathlib import Path
import sys

import numpy as np
import scipy
import soundfile as sf
import pystoi


def csv_write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def stoi_band_components(x, y, fs, m, u):
    """Expose standard STOI's correlations, preserving its exact operations.

    These are internal diagnostic band contributions, not new intelligibility
    measures validated separately against listeners.
    """
    x = u.resample_oct(x, m.FS, fs)
    y = u.resample_oct(y, m.FS, fs)
    x, y = u.remove_silent_frames(x, y, m.DYN_RANGE, m.N_FRAME, m.N_FRAME // 2)
    xs = u.stft(x, m.N_FRAME, m.NFFT, overlap=2).transpose()
    ys = u.stft(y, m.N_FRAME, m.NFFT, overlap=2).transpose()
    xt = np.sqrt(m.OBM @ np.abs(xs)**2)
    yt = np.sqrt(m.OBM @ np.abs(ys)**2)
    xx = np.array([xt[:, j-m.N:j] for j in range(m.N, xt.shape[1]+1)])
    yy = np.array([yt[:, j-m.N:j] for j in range(m.N, yt.shape[1]+1)])
    assert len(xx) > 0
    norm = np.linalg.norm(xx, axis=2, keepdims=True) / (np.linalg.norm(yy, axis=2, keepdims=True) + u.EPS)
    yp = np.minimum(yy * norm, xx * (1 + 10**(-m.BETA/20)))
    yp -= np.mean(yp, axis=2, keepdims=True)
    xx -= np.mean(xx, axis=2, keepdims=True)
    yp /= np.linalg.norm(yp, axis=2, keepdims=True) + u.EPS
    xx /= np.linalg.norm(xx, axis=2, keepdims=True) + u.EPS
    corr = np.sum(yp * xx, axis=2)
    return np.mean(corr, axis=0), int(len(corr))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source/'code'))
    from speechlink.core import source_encode, source_decode, block_latency
    m = importlib.import_module('pystoi.stoi'); u = importlib.import_module('pystoi.utils')
    assert pystoi.__version__ == '0.4.1' and m.FS == 10000 and m.NUMBAND == 15
    cfg = json.loads((args.source/'data/main_config.json').read_text())
    code_hash = hashlib.sha256(b''.join((args.source/'code/speechlink'/n).read_bytes() for n in ['core.py','run.py'])).hexdigest()
    assert code_hash == cfg['code_sha256']
    timing = []
    for d in [1,4,16,64]:
        collect = 1000 * 16*d/32000
        tx = 1000 * 31*d/62000
        full, extra, rate = block_latency(d)
        assert full == collect+tx == d and extra == d-1 and rate == 62000
        timing.append(dict(depth=d,source_block_bits=16*d,coded_block_bits=31*d,
            collection_ms=collect,transmission_ms=tx,serial_first_sample_wait_ms=full,
            serial_extra_wait_ms=extra,ideal_overlapped_block_period_ms=max(collect,tx)))
    csv_write(args.out/'timing_R1_C5.csv', timing)
    records = [r for r in csv.DictReader((args.source/'data/manifest.csv').open()) if r['split']=='analysis']
    originals = {r['clip_id']:r for r in csv.DictReader((args.source/'data/source_only_full_precision.csv').open())}
    assert len(records)==20
    bands = []; speakers = []; equivalence_max = 0.; original_max = 0.; auto_max = 0.
    source_values = {'haar_unquantized': [], 'haar_quantized': []}
    for r in records:
        path = args.source/'data'/r['file_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==r['sha256']
        x, fs = sf.read(path, dtype='float64'); assert fs==8000 and x.shape==(40000,)
        versions = {'haar_unquantized': np.repeat((x[0::2]+x[1::2])/2,2),
                    'haar_quantized': source_decode(source_encode(x))}
        for name, y in versions.items():
            band, segments = stoi_band_components(x,y,fs,m,u)
            standard = m.stoi(x,y,fs,extended=False)
            explicit = m.stoi(u.resample_oct(x,10000,fs),u.resample_oct(y,10000,fs),10000,extended=False)
            equivalence_max = max(equivalence_max, abs(float(band.mean())-standard))
            auto_max = max(auto_max, abs(explicit-standard))
            if name=='haar_quantized':original_max=max(original_max,abs(standard-float(originals[r['clip_id']]['stoi'])))
            source_values[name].append(band)
            speakers.append(dict(clip_id=r['clip_id'],speaker_id=r['speaker_id'],representation=name,
                standard_stoi=standard,lower_12_band_mean=float(np.mean(band[m.CF<=2000])),
                upper_3_band_mean=float(np.mean(band[m.CF>2000])),segments=segments))
            for j,(cf,score) in enumerate(zip(m.CF,band)):
                bins=np.flatnonzero(m.OBM[j]);freqs=np.arange(m.NFFT//2+1)*m.FS/m.NFFT
                bands.append(dict(clip_id=r['clip_id'],speaker_id=r['speaker_id'],representation=name,
                    band=j+1,center_hz=float(cf),first_fft_bin_hz=float(freqs[bins[0]]),
                    last_fft_bin_hz=float(freqs[bins[-1]]),band_correlation=float(score),segments=segments))
    assert equivalence_max<1e-12 and original_max<1e-12 and auto_max==0
    csv_write(args.out/'source_speaker_STOI_R1_C5.csv',speakers)
    csv_write(args.out/'source_band_STOI_R1_C5.csv',bands)
    summaries = {}
    for name, values in source_values.items():
        b=np.stack(values).mean(axis=0)
        summaries[name]=dict(stoi=float(b.mean()),lower_12_band_mean=float(b[m.CF<=2000].mean()),
                            upper_3_band_mean=float(b[m.CF>2000].mean()),band_means=b.tolist())
    # Independent sinusoid check for the pair-average/decimation/repetition path.
    # A 3 kHz input aliases to 1 kHz after 2:1 coefficient decimation.
    tones=[]; n=np.arange(8000)
    for f in [1000,2000,3000]:
        x=np.cos(2*np.pi*f*n/8000)
        coeff=(x[0::2]+x[1::2])/2
        folded=min(f,4000-f)
        amp=2*abs(np.sum(coeff*np.exp(-2j*np.pi*folded*np.arange(len(coeff))/4000)))/len(coeff)
        analytic=abs(np.cos(np.pi*f/8000))
        # At exactly 2 kHz the downsampled sinusoid is at Nyquist, where the
        # simple two-sided amplitude estimator needs a phase correction.
        if f!=2000:assert abs(amp-analytic)<1e-12
        tones.append(dict(input_hz=f,coefficient_alias_hz=folded,
            normalized_analysis_magnitude=analytic,analysis_gain_db=float(20*np.log10(analytic))))
    csv_write(args.out/'haar_filter_R1_C5.csv',tones)
    summary=dict(scope='R1 Comment 5: delay derivation and standard STOI resampling/source-band limitations',
        source_inputs=20,new_channel_realizations=0,production_code_unchanged=True,
        original_code_sha256=code_hash,all_twenty_WAV_hashes_verified=True,
        original_noiseless_STOI_max_difference=original_max,
        band_decomposition_max_difference=equivalence_max,
        internal_vs_explicit_resampling_max_difference=auto_max,
        band_centers_hz=m.CF.tolist(),summaries=summaries,timing=timing,
        definitions=dict(upper_band_group='three standard STOI bands with centers above 2 kHz; group means are internal contributions, not separate validated STOI scores',
            latency='Serial first-sample block wait is collection plus transmission; ideal overlap gives a block period, not automatically a first-sample latency',
            haar='Pair-mean normalized analysis magnitude abs(cos(pi*f/8000)); downsampled coefficient rate 4 kHz; omitted detail prevents filter-bank alias cancellation',
            attribution='Band differences are descriptive source distortion; they do not separate aliasing, image components, quantization and bandwidth loss causally'),
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
            soundfile=sf.__version__,pystoi=pystoi.__version__,
            pystoi_source_sha256=hashlib.sha256(Path(inspect.getfile(m)).read_bytes()).hexdigest()))
    (args.out/'summary_R1_C5.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:summary[k] for k in ['original_noiseless_STOI_max_difference','band_decomposition_max_difference','internal_vs_explicit_resampling_max_difference','summaries']},indent=2))


if __name__=='__main__': main()
