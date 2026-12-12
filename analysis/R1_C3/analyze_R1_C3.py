"""Bit-significance diagnostics for R1 C3; original experiment unchanged.

Enumerate isolated flips using the original decoder, then replay only the
400 existing GE-64, p=.05, D=1 trials cited in the review. Ground-truth bit
restoration is an OFFLINE sensitivity diagnostic, not a receiver algorithm.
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


def save_csv(path, rows):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(args.source/'code'))
    from speechlink.core import BCH31, source_encode, source_decode, channel_errors, seed_for, deinterleave
    cfg = json.loads((args.source/'data/main_config.json').read_text())
    digest = hashlib.sha256(b''.join((args.source/'code/speechlink'/n).read_bytes()
                                   for n in ['core.py','run.py'])).hexdigest()
    assert digest == cfg['code_sha256']
    # Exactly all 255 possible encoder values, all eight isolated flips.
    q = np.arange(-127,128,dtype=np.int8)
    bits = np.unpackbits(q.view(np.uint8), bitorder='big').reshape(-1,8)
    clean = source_decode(bits.ravel())
    flip_rows=[]
    for index in range(8):
        damaged=bits.copy(); damaged[:,index] ^= 1
        decoded=source_decode(damaged.ravel())
        delta=(decoded-clean).reshape(-1,2)
        expected=2**(7-index)/127
        assert np.allclose(np.abs(delta), expected, atol=1e-15, rtol=1e-14)
        assert np.array_equal(delta[:,0],delta[:,1])
        flip_rows.append(dict(serial_bit_index=index, label='MSB/sign' if index==0 else ('LSB' if index==7 else f'bit {7-index}'),
                              integer_weight=-128 if index==0 else 2**(7-index),
                              abs_sample_change=expected, squared_sample_change=expected**2,
                              ratio_squared_change_to_lsb=4**(7-index),
                              tested_encoder_values=255))
    with ZipFile(args.source/'data/main_results.zip') as archive:
        trial_bytes=archive.read('results/trials.csv')
        originals=list(csv.DictReader(io.StringIO(trial_bytes.decode())))
    assert len(originals)==25600
    selected=[r for r in originals if float(r['target_ber'])==.05 and int(r['bad_mean'])==64 and int(r['depth'])==1]
    assert len(selected)==400
    lookup={(r['clip_id'],int(r['repeat'])):r for r in selected}
    with (args.source/'data/manifest.csv').open() as stream:
        inputs=[r for r in csv.DictReader(stream) if r['split']=='analysis']
    bch=BCH31(); rows=[]; plane_errors=np.zeros(8,dtype=np.int64)
    maxdiff=dict.fromkeys(['raw_ber','decoded_ber','mse','snr_db','channel_mse'],0.)
    for record in inputs:
        path=args.source/'data'/record['file_path']
        assert hashlib.sha256(path.read_bytes()).hexdigest()==record['sha256']
        x,fs=sf.read(path,dtype='float64'); assert fs==8000 and len(x)==40000
        tx=source_encode(x); encoded,pad=bch.encode(tx,block_multiple=64)
        assert len(encoded)==311488 and pad==768
        x0=source_decode(tx); tx_bytes=tx.reshape(-1,8)
        for repeat in range(20):
            rng=np.random.default_rng(seed_for(cfg['seed'],cfg['mode'],record['clip_id'],repeat,.05,64,'channel'))
            errors,_=channel_errors(len(encoded),.05,64,rng,p_good=cfg['p_good'],p_bad=cfg['p_bad'])
            decoded,_=bch.decode(deinterleave(encoded^errors,1)); rx=decoded[:len(tx)]
            err=(rx!=tx).reshape(-1,8); plane_errors+=err.sum(axis=0).astype(np.int64)
            variants={'original':rx,'restore_MSB_only':rx.copy(),'restore_LSB_only':rx.copy(),'noiseless_source':tx}
            variants['restore_MSB_only'].reshape(-1,8)[:,0]=tx_bytes[:,0]
            variants['restore_LSB_only'].reshape(-1,8)[:,7]=tx_bytes[:,7]
            original=lookup[(record['clip_id'],repeat)]
            for name,payload in variants.items():
                y=source_decode(payload)
                mse=float(np.mean((x-y)**2))
                snr=float(10*np.log10((np.sum(x*x)+1e-20)/(np.sum((x-y)**2)+1e-20)))
                ch_mse=float(np.mean((x0-y)**2))
                row=dict(clip_id=record['clip_id'],speaker_id=record['speaker_id'],repeat=repeat,
                         variant=name,mse=mse,snr_db=snr,channel_mse=ch_mse)
                if name=='original':
                    checks=dict(raw_ber=float(errors.mean()),decoded_ber=float((rx!=tx).mean()),
                                mse=mse,snr_db=snr,channel_mse=ch_mse)
                    for metric,value in checks.items():
                        difference=abs(value-float(original[metric])); maxdiff[metric]=max(maxdiff[metric],difference)
                        assert difference<1e-13,(metric,value,original[metric])
                    # Exact byte error decomposition: sign and seven lower bits.
                    true_q=np.packbits(tx,bitorder='big').view(np.int8).astype(float)
                    rec_q=np.packbits(rx,bitorder='big').view(np.int8).astype(float)
                    sign_delta=-128*(rx.reshape(-1,8)[:,0].astype(float)-tx_bytes[:,0])/127
                    other_delta=(rec_q-true_q)/127-sign_delta
                    sign_mse=float(np.mean(sign_delta**2)); low_mse=float(np.mean(other_delta**2))
                    cross=float(2*np.mean(sign_delta*other_delta))
                    assert np.isclose(sign_mse+low_mse+cross,ch_mse,atol=1e-16)
                    row.update(msb_component_mse=sign_mse,lower_seven_component_mse=low_mse,cross_term=cross)
                else:
                    row.update(msb_component_mse='',lower_seven_component_mse='',cross_term='')
                rows.append(row)
        print(f"Verified {record['clip_id']}: {len(rows)//4}/400 original trials",flush=True)
    summaries=[]
    for name in ['noiseless_source','original','restore_MSB_only','restore_LSB_only']:
        group=[r for r in rows if r['variant']==name]
        assert len(group)==400
        summaries.append(dict(variant=name,trials=400,
            mean_mse=float(np.mean([r['mse'] for r in group])),
            mean_snr_db=float(np.mean([r['snr_db'] for r in group])),
            mean_channel_mse=float(np.mean([r['channel_mse'] for r in group]))))
    for index,row in enumerate(flip_rows):
        row['residual_bit_errors_in_400_trials']=int(plane_errors[index])
        row['residual_bit_error_rate']=float(plane_errors[index]/8000000)
    baseline=summaries[1]
    for row in summaries:
        row['channel_mse_relative_decrease_pct']=100*(1-row['mean_channel_mse']/baseline['mean_channel_mse'])
    originals_replayed=[r for r in rows if r['variant']=='original']
    result=dict(scope='GE-64, target raw BER .05, D=1: illustrative condition cited by Reviewer 1 Comment 3',
        original_trial_rows=25600,replayed_original_rows=400,new_channel_realizations=0,
        exhaustive_isolated_flips=2040, all_twenty_input_hashes_verified=True,
        original_code_sha256=digest,original_trials_sha256=hashlib.sha256(trial_bytes).hexdigest(),
        max_original_metric_replay_difference=maxdiff,bit_sensitivity=flip_rows,
        counterfactual_summaries=summaries,
        exact_channel_mse_decomposition={k:float(np.mean([r[k] for r in originals_replayed]))
            for k in ['msb_component_mse','lower_seven_component_mse','cross_term']},
        interpretation=dict(restoration='Offline ground-truth diagnostic only; not a feasible receiver, UEP result or predictive bound',
            scope='One selected condition, not a causal decomposition of all 25600 trials or perceptual scores',
            multiple_errors='Signed bit contributions have cross terms; squared isolated-flip magnitudes cannot be added as shares of observed MSE',
            sign_flip='128/127 normalized sample units per affected sample; two consecutive samples per coefficient',
            lsb_flip='1/127 normalized sample units; ratio 128 in amplitude, 16384 in squared error'),
        environment=dict(python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__))
    save_csv(args.out/'isolated_bit_sensitivity_R1_C3.csv',flip_rows)
    save_csv(args.out/'counterfactual_trials_R1_C3.csv',rows)
    save_csv(args.out/'counterfactual_summary_R1_C3.csv',summaries)
    (args.out/'summary_R1_C3.json').write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))


if __name__=='__main__':
    main()
