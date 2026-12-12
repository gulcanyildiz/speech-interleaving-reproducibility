"""Replay existing BER/STOI ranking contrasts and locate residual errors.

Primary target raw BER=.005; secondary=.01. GE L=16/64, D=1, all twenty
speakers and twenty repetitions: 1600 existing rows, no new realizations.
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
import scipy
import soundfile as sf


METRICS=['decoded_ber','stoi','segsnr_db','corrupted_frame_pct','corrupted_active_frame_pct',
         'msb_errors','msb_corrupted_frame_pct','corrupted_frame_runs','bits_per_corrupted_frame']


def save_csv(path,rows):
    with path.open('w',newline='') as stream:
        w=csv.DictWriter(stream,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(args.source/'code'))
    from speechlink.core import BCH31,source_encode,source_decode,channel_errors,seed_for,audio_metrics
    cfg=json.loads((args.source/'data/main_config.json').read_text())
    code_sha=hashlib.sha256(b''.join((args.source/'code/speechlink'/n).read_bytes() for n in ['core.py','run.py'])).hexdigest()
    assert code_sha==cfg['code_sha256']
    with ZipFile(args.source/'data/main_results.zip') as archive:
        data=archive.read('results/trials.csv')
    originals=list(csv.DictReader(io.StringIO(data.decode())))
    assert len(originals)==25600
    targets=[.005,.01];lengths=[16,64]
    selected=[r for r in originals if float(r['target_ber']) in targets and int(r['bad_mean']) in lengths and int(r['depth'])==1]
    assert len(selected)==1600
    lookup={(r['clip_id'],int(r['repeat']),float(r['target_ber']),int(r['bad_mean'])):r for r in selected}
    with (args.source/'data/manifest.csv').open() as stream:
        inputs=[r for r in csv.DictReader(stream) if r['split']=='analysis']
    assert len(inputs)==20
    original_summary=list(csv.DictReader((args.source/'data/main_summary_full_precision.csv').open()))
    bch=BCH31();rows=[];frame_rows=[]
    maxdiff=dict.fromkeys(['raw_ber','decoded_ber','mse','snr_db','segsnr_db','stoi','channel_mse'],0.)
    for record in inputs:
        path=args.source/'data'/record['file_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        x,fs=sf.read(path,dtype='float64');assert fs==8000 and len(x)==40000
        bits=source_encode(x);coded,pad=bch.encode(bits,block_multiple=64)
        assert len(coded)==311488 and pad==768
        x0=source_decode(bits)
        energy=np.sum(x.reshape(250,160)**2,axis=1)
        active=energy>max(1e-12,float(energy.max())*1e-4)
        for repeat in range(20):
            for target in targets:
                for length in lengths:
                    rng=np.random.default_rng(seed_for(cfg['seed'],cfg['mode'],record['clip_id'],repeat,target,length,'channel'))
                    mask,state=channel_errors(len(coded),target,length,rng,p_good=cfg['p_good'],p_bad=cfg['p_bad'])
                    decoded,_=bch.decode(coded^mask);payload=decoded[:len(bits)]
                    residual=(payload!=bits).reshape(20000,8)
                    y=source_decode(payload)
                    metrics=audio_metrics(x,y,compute_stoi=True)
                    values=dict(raw_ber=float(mask.mean()),decoded_ber=float(residual.mean()),
                                channel_mse=float(np.mean((x0-y)**2)),**metrics)
                    original=lookup[(record['clip_id'],repeat,target,length)]
                    for metric,value in values.items():
                        delta=abs(value-float(original[metric]));maxdiff[metric]=max(maxdiff[metric],delta)
                        assert delta<1e-11,(metric,value,original[metric])
                    # Each 20 ms frame holds 160 samples, 80 source bytes, 640 payload bits.
                    frame_counts=residual.reshape(250,80,8).sum(axis=(1,2))
                    corrupted=frame_counts>0
                    waveform_corrupt=(y!=x0).reshape(250,160).any(axis=1)
                    assert np.array_equal(corrupted,waveform_corrupt)
                    sign_counts=residual[:,0].reshape(250,80).sum(axis=1)
                    sign_frames=sign_counts>0
                    runs=int(np.count_nonzero(corrupted & ~np.r_[False,corrupted[:-1]]))
                    corrupted_n=int(corrupted.sum());active_n=int(active.sum())
                    row=dict(clip_id=record['clip_id'],speaker_id=record['speaker_id'],repeat=repeat,
                             target_ber=target,bad_mean=length,depth=1,frames=250,active_frames=active_n,
                             residual_bit_errors=int(residual.sum()),corrupted_frames=corrupted_n,
                             corrupted_frame_pct=float(corrupted.mean()*100),
                             corrupted_active_frames=int((corrupted&active).sum()),
                             corrupted_active_frame_pct=float(corrupted[active].mean()*100),
                             msb_errors=int(residual[:,0].sum()),msb_corrupted_frame_pct=float(sign_frames.mean()*100),
                             corrupted_frame_runs=runs,
                             bits_per_corrupted_frame=float(residual.sum()/corrupted_n) if corrupted_n else 0.,
                             **values)
                    for index in range(8):row[f'bit_{7-index}_errors']=int(residual[:,index].sum())
                    rows.append(row)
                    # Retain full frame evidence for the primary contrast (800 × 250 frames).
                    if target==.005:
                        for frame in range(250):
                            frame_rows.append(dict(clip_id=record['clip_id'],repeat=repeat,bad_mean=length,
                                frame_index=frame,active=int(active[frame]),residual_bit_errors=int(frame_counts[frame]),
                                msb_errors=int(sign_counts[frame])))
        print(f"Verified {record['clip_id']}: {len(rows)}/1600 rows",flush=True)
    speakers=sorted(r['speaker_id'] for r in inputs)
    speaker_rows=[];summaries=[];paired=[]
    for target in targets:
        means={}
        for length in lengths:
            group=[r for r in rows if r['target_ber']==target and r['bad_mean']==length]
            assert len(group)==400
            values=[]
            for speaker in speakers:
                s=[r for r in group if r['speaker_id']==speaker];assert len(s)==20
                means_row=dict(speaker_id=speaker,target_ber=target,bad_mean=length,
                               **{m:float(np.mean([r[m] for r in s])) for m in METRICS})
                speaker_rows.append(means_row);values.append([means_row[m] for m in METRICS])
            values=np.array(values);means[length]=values
            indices=np.random.default_rng(seed_for(20261120,'bootstrap',target,length)).integers(0,20,size=(2000,20))
            row=dict(target_ber=target,bad_mean=length,depth=1,speakers=20,repeats=20)
            original=next(r for r in original_summary if float(r['target_ber'])==target and int(r['bad_mean'])==length and int(r['depth'])==1)
            for j,metric in enumerate(METRICS):
                column=values[:,j];lo,hi=np.quantile(column[indices].mean(axis=1),[.025,.975])
                row[metric]=float(column.mean());row[metric+'_lo']=float(lo);row[metric+'_hi']=float(hi)
                if metric in ['decoded_ber','stoi','segsnr_db']:
                    for suffix in ['','_lo','_hi']:
                        assert abs(row[metric+suffix]-float(original[metric+suffix]))<1e-11
            row['pooled_bits_per_corrupted_frame']=sum(r['residual_bit_errors'] for r in group)/sum(r['corrupted_frames'] for r in group)
            pi=(target-.001)/(.5-.001)
            row['p_gb']=pi/(length*(1-pi));row['expected_bad_entries_per_transmitted_bit']=pi/length
            summaries.append(row)
        indices=np.random.default_rng(seed_for(20261120,'R1_C4_paired',target)).integers(0,20,size=(2000,20))
        delta=means[64]-means[16]
        for j,metric in enumerate(METRICS):
            # Preserve the existing cross-channel BER/STOI contrast protocol.
            contrast_indices=(np.random.default_rng(20261120).integers(0,20,size=(20000,20))
                              if metric in ['decoded_ber','stoi'] else indices)
            lo,hi=np.quantile(delta[contrast_indices,j].mean(axis=1),[.025,.975])
            paired.append(dict(target_ber=target,contrast='GE64 minus GE16, D=1',metric=metric,
                               mean_difference=float(delta[:,j].mean()),lower_95=float(lo),upper_95=float(hi),
                               positive_speakers=int((delta[:,j]>0).sum()),negative_speakers=int((delta[:,j]<0).sum()),
                               bootstrap_draws=len(contrast_indices)))
    summary=dict(scope='BER/STOI ranking mechanism at D=1, GE16 versus GE64',primary_target_ber=.005,secondary_target_ber=.01,
        original_rows=25600,replayed_existing_rows=1600,new_channel_realizations=0,
        original_code_sha256=code_sha,original_trials_sha256=hashlib.sha256(data).hexdigest(),
        all_twenty_input_hashes_verified=True,max_metric_replay_difference=maxdiff,
        definitions=dict(frame='Nonoverlapping 20 ms, 160 samples, 80 source bytes, 640 payload bits; 250 frames per trial',
            corrupted_frame='At least one wrong post-BCH payload bit; verified equivalent to y differing from noiseless source reconstruction in that frame',
            active_frame='Original clean-energy mask used in segmental SNR; not standardized speech activity',
            msb_errors='Wrong sign bits among 20000 decoded source bytes per five-second trial',
            msb_corrupted_frame='At least one wrong sign bit in a 20 ms frame',
            bits_per_corrupted_frame='Per-trial residual-bit count divided by number of corrupted frames, then speaker mean',
            pooled_ratio='Sum of errors divided by sum of corrupted frames; reported separately from mean trial ratio',
            uncertainty='2000 speaker resamples for condition means and new diagnostics; existing paired cross-channel BER/STOI contrasts retain 20000 draws with seed 20261120',
            scope='20 ms bins are diagnostics and segmental-SNR bins, not the internal STOI analysis windows; no complete perceptual causal attribution'),
        condition_summaries=summaries,paired_contrasts=paired,
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    save_csv(args.out/'trial_diagnostics_R1_C4.csv',rows)
    save_csv(args.out/'primary_frame_evidence_R1_C4.csv',frame_rows)
    save_csv(args.out/'speaker_means_R1_C4.csv',speaker_rows)
    save_csv(args.out/'condition_summary_R1_C4.csv',summaries)
    save_csv(args.out/'paired_contrasts_R1_C4.csv',paired)
    (args.out/'summary_R1_C4.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(dict(checks=maxdiff,conditions=summaries,contrasts=paired),indent=2))


if __name__=='__main__':main()
