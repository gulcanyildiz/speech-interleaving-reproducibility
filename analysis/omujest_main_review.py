"""Verify and summarize the uploaded OMUJEST experiment without rerunning speech.

Usage: python omujest_main_review.py input_results.zip output_directory
Requires numpy and matplotlib. Original audio and original experiment are not changed.
"""
from collections import Counter, defaultdict
import csv
import hashlib
import io
import json
from pathlib import Path
import sys
import zipfile

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter


def seed_for(base, *labels):
    return int.from_bytes(hashlib.sha256('|'.join(map(str,(base,)+labels)).encode()).digest()[:8],'big')


def write_csv(path, rows):
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def main():
    source=Path(sys.argv[1]);out=Path(sys.argv[2]);out.mkdir(parents=True,exist_ok=True)
    figures=out/'figures';figures.mkdir(exist_ok=True)
    with zipfile.ZipFile(source) as z:
        if z.testzip() is not None:raise ValueError('Archive integrity error')
        read=lambda name:list(csv.DictReader(io.StringIO(z.read(name).decode())))
        config=json.loads(z.read('results/config.json'))
        environment=json.loads(z.read('results/environment.json'))
        rows=read('results/trials.csv');summary=read('results/summary.csv')
        clean=read('results/source_only.csv');manifest=read('data/manifest.csv')
        for name in ['config.json','environment.json','source_only.csv','summary.csv']:
            (out/('original_'+name)).write_bytes(z.read('results/'+name))
        (out/'original_manifest.csv').write_bytes(z.read('data/manifest.csv'))
    keys=['clip_id','repeat','target_ber','bad_mean','depth']
    if len(rows)!=25600 or len({tuple(r[k] for k in keys) for r in rows})!=25600:
        raise ValueError('Missing/duplicate trial rows')
    numeric=[k for k in rows[0] if k not in ['clip_id','speaker_id','channel']]
    if any(not np.isfinite(float(r[k])) for r in rows for k in numeric):
        raise ValueError('Nonfinite trial metric')
    inputs={r['clip_id']:r for r in config['inputs']}
    manifests={r['clip_id']:r for r in manifest}
    assert all(manifests[k]['sha256']==v['sha256'] and manifests[k]['speaker_id']==v['speaker_id']
               and manifests[k]['split']=='analysis' for k,v in inputs.items())
    pilots={r['speaker_id'] for r in manifest if r['split']=='pilot'}
    speakers=sorted({r['speaker_id'] for r in rows})
    assert len(speakers)==20 and not pilots.intersection(speakers)
    assert {r['clip_id'] for r in rows}==set(inputs)
    groups=defaultdict(lambda:defaultdict(list));paired=defaultdict(list)
    for r in rows:
        assert r['speaker_id']==inputs[r['clip_id']]['speaker_id']
        assert int(r['coded_bits'])==311488 and int(r['payload_bits'])==160000 and int(r['padding_bits'])==768
        assert float(r['line_bps'])==62000 and float(r['block_wait_model_ms'])==int(r['depth'])
        assert float(r['extra_wait_model_ms'])==int(r['depth'])-1
        groups[(float(r['target_ber']),int(r['bad_mean']),int(r['depth']))][r['speaker_id']].append(r)
        paired[tuple(r[k] for k in keys[:-1])].append(r)
    assert all(len(v)==4 and len({r['raw_ber'] for r in v})==1 for v in paired.values())
    assert len(groups)==64
    for g in groups.values():
        assert set(g)==set(speakers)
        assert all(len(v)==20 and {int(r['repeat']) for r in v}==set(range(20)) for v in g.values())
    metrics=['decoded_ber','payload_word_error_rate','mse','snr_db','segsnr_db','stoi','raw_ber']
    vectors={k:{m:np.array([np.mean([float(r[m]) for r in g[s]]) for s in speakers]) for m in metrics}
             for k,g in groups.items()}
    S={(float(r['target_ber']),int(r['bad_mean']),int(r['depth'])):r for r in summary}
    max_summary_error=0.
    for key,r in S.items():
        p,bad,d=key
        index=np.random.default_rng(seed_for(20261120,'bootstrap',p,bad)).integers(0,20,(2000,20))
        for metric in metrics:
            a=vectors[key][metric]
            mean=float(a.mean());lo,hi=np.quantile(a[index].mean(axis=1),[.025,.975])
            max_summary_error=max(max_summary_error,abs(mean-float(r[metric])),abs(lo-float(r[metric+'_lo'])),abs(hi-float(r[metric+'_hi'])))
        for metric in ['stoi','decoded_ber']:
            delta=vectors[key][metric]-vectors[(p,bad,1)][metric]
            lo,hi=np.quantile(delta[index].mean(axis=1),[.025,.975])
            max_summary_error=max(max_summary_error,abs(float(delta.mean())-float(r[metric+'_delta_D1'])),
                                  abs(lo-float(r[metric+'_delta_D1_lo'])),abs(hi-float(r[metric+'_delta_D1_hi'])))
    assert max_summary_error<1e-12
    source_stoi=float(np.mean([float(r['stoi']) for r in clean]))
    checked={'input_zip_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
             'trials':len(rows),'conditions':len(groups),'independent_speakers':20,'channel_repeats':20,
             'paired_error_streams':len(paired),'finite_metrics':True,'equal_bit_budget':True,
             'same_raw_ber_across_depths':True,'pilot_analysis_speakers_disjoint':True,
             'all_summary_means_CIs_and_paired_CIs_recomputed':True,'max_summary_error':max_summary_error,
             'source_stoi_mean':source_stoi,'payload_bits_evaluated_per_condition':64000000,
             'original_audio_present':False,'code_sha256':config['code_sha256']}
    (out/'verification.json').write_text(json.dumps(checked,indent=2))
    gains=[]
    for p in config['bers']:
        for bad in [4,16,64]:
            base=S[(p,bad,1)];last=S[(p,bad,64)];middle=S[(p,bad,16)]
            gain=float(last['stoi'])-float(base['stoi'])
            delta=vectors[(p,bad,64)]['stoi']-vectors[(p,bad,1)]['stoi']
            gains.append({'target_raw_ber':p,'mean_bad_state_bits':bad,
                          'stoi_D1':float(base['stoi']),'stoi_D16':float(middle['stoi']),'stoi_D64':float(last['stoi']),
                          'stoi_gain_D64_vs_D1':gain,'gain_CI_low':float(last['stoi_delta_D1_lo']),
                          'gain_CI_high':float(last['stoi_delta_D1_hi']),
                          'decoded_BER_D1':float(base['decoded_ber']),'decoded_BER_D64':float(last['decoded_ber']),
                          'relative_BER_reduction_percent':100*(1-float(last['decoded_ber'])/float(base['decoded_ber'])),
                          'D16_fraction_of_D64_stoi_gain':(float(middle['stoi'])-float(base['stoi']))/gain,
                          'speakers_improved_D64':int(np.sum(delta>0)),
                          'extra_block_wait_D16_ms':15,'extra_block_wait_D64_ms':63})
    write_csv(out/'ge_gains_and_tradeoffs.csv',gains)
    # Exploratory operating map; tolerance chosen after seeing the main experiment.
    operating=[]
    for p in config['bers']:
        for bad in config['bad_means']:
            best=max(float(S[(p,bad,d)]['stoi']) for d in config['depths'])
            for tolerance in [.005,.01,.02]:
                depth=min(d for d in config['depths'] if best-float(S[(p,bad,d)]['stoi'])<=tolerance)
                operating.append({'target_raw_ber':p,'mean_bad_state_bits':bad,'allowed_STOI_gap_to_best_tested_mean':tolerance,
                                  'selected_depth':depth,'extra_block_wait_ms':depth-1,
                                  'selected_STOI':float(S[(p,bad,depth)]['stoi']),'best_tested_mean_STOI':best,
                                  'analysis_status':'post_hoc_descriptive_not_adaptive_algorithm'})
    write_csv(out/'exploratory_operating_map.csv',operating)
    mismatches=[]
    for p in [.005,.01]:
        for metric in ['stoi','decoded_ber']:
            delta=vectors[(p,64,1)][metric]-vectors[(p,16,1)][metric]
            idx=np.random.default_rng(20261120).integers(0,20,(20000,20))
            lo,hi=np.quantile(delta[idx].mean(axis=1),[.025,.975])
            mismatches.append({'target_raw_ber':p,'depth':1,'contrast':'GE64_minus_GE16','metric':metric,
                               'mean_difference':float(delta.mean()),'CI_low':float(lo),'CI_high':float(hi),
                               'bootstrap_draws':20000,'analysis_status':'exploratory_pointwise_CI'})
    write_csv(out/'BER_STOI_ranking_contrasts.csv',mismatches)

    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
    colors=['#355c7d','#3b9a78','#e3a02b','#b94747']
    def save(fig,name):
        fig.savefig(figures/(name+'.png'),dpi=220,bbox_inches='tight')
        fig.savefig(figures/(name+'.pdf'),bbox_inches='tight')
        plt.close(fig)
    for metric,label,name in [('decoded_ber','Decoded payload BER','Fig_R1_BER'),('stoi','STOI','Fig_R2_STOI')]:
        fig,axes=plt.subplots(2,2,figsize=(9.4,6.9),sharey=True)
        for ax,bad in zip(axes.ravel(),config['bad_means']):
            for color,d in zip(colors,config['depths']):
                y=[float(S[(p,bad,d)][metric]) for p in config['bers']]
                if metric=='decoded_ber':y=np.where(np.array(y)>0,y,np.nan)
                ax.plot(config['bers'],y,color=color,marker='o',ms=4,label=f'D={d}')
            if metric=='stoi':ax.axhline(source_stoi,color='0.45',ls='--',lw=.9)
            ax.set_xscale('log');ax.set_xticks(config['bers']);ax.set_xticklabels([f'{100*p:g}' for p in config['bers']])
            ax.xaxis.set_minor_formatter(NullFormatter())
            if metric=='decoded_ber':ax.set_yscale('log')
            ax.set_title('Independent BSC' if bad==0 else f'GE: mean bad-state duration = {bad} bit intervals',fontsize=10.5)
            ax.set_xlabel('Target raw BER (%)');ax.grid(alpha=.2)
        axes[0,0].set_ylabel(label);axes[1,0].set_ylabel(label);axes[0,1].legend(fontsize=9)
        fig.tight_layout();save(fig,name)
    fig,axes=plt.subplots(2,2,figsize=(10.3,7.3),sharex=True,sharey=True)
    for ax,p in zip(axes.ravel(),config['bers']):
        for color,bad in zip(colors,config['bad_means']):
            y=np.array([float(S[(p,bad,d)]['stoi']) for d in config['depths']])
            lo=np.array([float(S[(p,bad,d)]['stoi_lo']) for d in config['depths']])
            hi=np.array([float(S[(p,bad,d)]['stoi_hi']) for d in config['depths']])
            x=[d-1 for d in config['depths']]
            ax.plot(x,y,color=color,marker='o',ms=4,label='BSC' if bad==0 else f'GE {bad}')
            ax.fill_between(x,lo,hi,color=color,alpha=.075)
        ax.axhline(source_stoi,color='0.45',ls='--',lw=.8)
        ax.set_title(f'Target raw BER {100*p:g}%');ax.set_xticks([0,3,15,63]);ax.grid(alpha=.2)
    axes[0,0].set_ylabel('STOI');axes[1,0].set_ylabel('STOI')
    axes[1,0].set_xlabel('Modeled extra block wait (ms)');axes[1,1].set_xlabel('Modeled extra block wait (ms)')
    axes[0,1].legend(fontsize=9)
    fig.tight_layout();save(fig,'Fig_R3_quality_delay_all_BERs')
    fig,axes=plt.subplots(1,2,figsize=(8,3.5))
    for ax,metric,label in zip(axes,['decoded_ber','stoi'],['Decoded payload BER','STOI']):
        vals=[float(S[(.005,b,1)][metric]) for b in [16,64]]
        ax.bar(['GE 16','GE 64'],vals,color=[colors[2],colors[3]],width=.55)
        ax.set_ylabel(label);ax.set_title('Target raw BER 0.5%, D=1');ax.grid(axis='y',alpha=.15)
        for i,value in enumerate(vals):ax.annotate(f'{value:.6f}' if metric=='decoded_ber' else f'{value:.4f}',(i,value),ha='center',va='bottom',fontsize=10)
        ax.set_ylim(0,max(vals)*1.2)
    fig.tight_layout();save(fig,'Fig_R4_BER_STOI_ranking')

    def table_stoi(p):
        lines=['| Kanal | D=1 | D=4 | D=16 | D=64 |','|---|---:|---:|---:|---:|']
        for b in config['bad_means']:
            lines.append('| '+('BSC' if b==0 else f'GE–{b}')+' | '+' | '.join(f"{float(S[(p,b,d)]['stoi']):.4f}" for d in config['depths'])+' |')
        return '\n'.join(lines)
    a=S[(.01,16,1)];b=S[(.01,16,64)];short16=S[(.01,4,16)];short64=S[(.01,4,64)]
    gap_short=float(short64['stoi'])-float(short16['stoi'])
    report=f'''# OMUJEST — Ana deney değerlendirmesi v0.1

Tarih: 20 Kasım 2026. Kaynak: `OMUJEST_Ana_Deney_Sonuclar_v0_1.zip`.

## Genel karar

Deney verileri tutarlı ve yazım için kullanılabilir. Bu kapsamda zorunlu yeni bir simülasyon ihtiyacı saptanmadı. Çalışma, standart bir Haar–BCH zincirinde interleaving derinliği ile konuşma anlaşılırlığı, bit hatası ve tanımlanmış tamponlama gecikmesi arasındaki ilişkiyi inceleyen sınırlı katkılı deneysel bir makale olarak kurulmalıdır. Yeni bir FEC/interleaver tasarımı veya ilk uygulama iddiası desteklenmiş değildir.

## 1. Bütünlük ve yeniden hesaplama

- 25.600 satırın tamamı var; yinelenen veya eksik deney anahtarı yok.
- 20 bağımsız konuşmacı, her koşulda 20 kanal tekrarı; 64 koşulun her birinde 400 satır.
- Pilot konuşmacıları ana deney konuşmacılarından ayrık.
- Girdi kimlikleri ve SHA256 özetleri veri manifesti ile eşleşiyor.
- Bütün sayısal ölçümler sonlu; NaN/sonsuz değer yok.
- Her karşılaştırmada 160.000 payload biti, 768 ortak dolgu biti ve 311.488 kodlanmış bit var.
- Aynı kayıt/tekrar/kanal koşulunda bütün derinliklerin gerçekleşen ham BER değeri aynı.
- 6.400 hata süreci dört derinliğe eşleştirilmiş; 25.600 satırın tamamı bağımsız konuşmacı deneyi sayılmamalı.
- Özet ortalamalar, konuşmacı bootstrap güven aralıkları ve D=1'e göre eşleştirilmiş fark aralıkları ham CSV'den yeniden hesaplandı. En büyük sayısal fark {max_summary_error:.3g}.
- Koşul başına değerlendirilen payload bit sayısı 64.000.000. Tekil konuşma içeriği 20×5=100 saniye.
- Arşiv ses dosyalarını içermiyor. STOI/MSE bu incelemede dalga biçiminden yeniden hesaplanmadı; kayıtlı ölçümler ve özet hesapları doğrulandı.

## 2. Kanalsız kaynak referansı

Haar seviye-1 yaklaşım katsayılarının gönderildiği, detayların sıfırlandığı 8 bit kaynak zincirinde ortalama STOI **{source_stoi:.6f}**. Konuşmacılar arasındaki aralık {min(float(r['stoi']) for r in clean):.4f}–{max(float(r['stoi']) for r in clean):.4f}. Ortalama MSE {np.mean([float(r['mse']) for r in clean]):.8f}; ortalama toplam SNR {np.mean([float(r['snr_db']) for r in clean]):.3f} dB.

Bu değer kanalsız referanstır; matematiksel bir STOI üst sınırı değildir. Kanal sonuçları kaynak zincirinin kendi kaybıyla birlikte yorumlanmalı, sıfır kanal hatasında kusursuz dalga biçimi beklenmemelidir.

## 3. Hedef ham BER %1: ana STOI karşılaştırması

{table_stoi(.01)}

GE–L, kötü kanal durumunun L bit aralığı süren ortalama kalışını belirtir. Ardışık yanlış bit sayısıyla aynı değildir. BSC ve GE arasında hedef/durağan BER eşleştirilmiştir; sonlu akışlarda gerçekleşen BER biraz değişir. Aynı kanal içindeki derinlik karşılaştırmaları tam olarak aynı hata maskesini kullanır.

GE–16'da D=1→64 ile STOI {float(a['stoi']):.4f}→{float(b['stoi']):.4f}. Eşleştirilmiş ortalama artış {float(b['stoi_delta_D1']):.4f}; noktasal yüzde 95 bootstrap aralığı [{float(b['stoi_delta_D1_lo']):.4f}, {float(b['stoi_delta_D1_hi']):.4f}]. Payload BER {float(a['decoded_ber']):.8f}→{float(b['decoded_ber']):.8f}; göreli azalma %{100*(1-float(b['decoded_ber'])/float(a['decoded_ber'])):.2f}.

GE koşullarının 12'sinin tamamında D=64'ün D=1'e göre konuşmacı başına ortalama STOI farkı 20 konuşmacının tamamında pozitiftir. Bu sonuç mevcut konuşmacılar, hata modeli ve kod yapılandırmasıyla sınırlıdır.

## 4. Kalite–gecikme açısından en kullanışlı bulgu

%1 ham BER ve GE–4'te D=16 STOI={float(short16['stoi']):.6f}, D=64 STOI={float(short64['stoi']):.6f}; fark yalnızca {gap_short:.6f}. D=16, D=1→64 STOI artışının %{100*(float(short16['stoi'])-float(S[(.01,4,1)]['stoi']))/(float(short64['stoi'])-float(S[(.01,4,1)]['stoi'])):.2f}'sini sağlar.

Tanımlı blok modelinde ek bekleme D=16 için 15 ms, D=64 için 63 ms; fark 48 ms ve göreli azalma %76,19. Bu, gerçek zamanlı ölçülmüş uçtan uca gecikme değildir; 62 kbit/s hat hızındaki store-and-forward blok modelidir. İşlemci, yayılım, ağ, oynatma ve ortak Haar beklemesi dahil değildir.

GE–64 ve %1 BER'de D=16 STOI={float(S[(.01,64,16)]['stoi']):.4f}, D=64 STOI={float(S[(.01,64,64)]['stoi']):.4f}; uzun kötü durumlarda daha büyük derinliğin getirisi daha belirgindir. Kısa GE–4 koşullarında D=16, incelenen dört BER düzeyinde D=64'ün D=1'e göre artışının yaklaşık %92,84–99,80'ini sağlar.

`exploratory_operating_map.csv`, en iyi incelenen ortalama STOI'den 0,005/0,01/0,02 uzaklık sınırında kalan en küçük derinliği gösterir. Bu sınırlar sonuçlar görüldükten sonra betimleme için seçilmiştir; önceden kaydedilmiş eşik, evrensel dinlenebilirlik standardı veya çevrim içi uyarlama algoritması değildir.

## 5. BER ve anlaşılırlık sıralaması her zaman aynı değil

%0,5 hedef BER ve D=1'de GE–16 payload BER={float(S[(.005,16,1)]['decoded_ber']):.8f}, STOI={float(S[(.005,16,1)]['stoi']):.4f}; GE–64 payload BER={float(S[(.005,64,1)]['decoded_ber']):.8f}, STOI={float(S[(.005,64,1)]['stoi']):.4f}. GE–64 daha yüksek BER'e rağmen daha yüksek STOI vermiştir. %1 BER'de de benzer sıralama farkı var.

Bu bulgu BER'in konuşma anlaşılırlığını tek başına açıklamadığını gösterir. Kalan hataların zamansal ve bit önemine göre dağılımı olası açıklamadır; kalan bit hata dizilerinin zamansal yapısını doğrudan çözümleyen ek bir analiz yapılmış gibi sunulmamalıdır. Bu karşılaştırmalar keşifsel ve noktasal aralıklarla raporlanır.

## 6. Kontrol koşulu ve yüksek hata bölgesi

BSC'de derinlikle tutarlı bir kalite artışı yoktur. D=1'e göre STOI farkları küçüktür. İki noktasal yüzde 95 aralık sıfırı dışlayan küçük negatif fark içerir: %2 BER/D=64 için -0,002960; %5 BER/D=4 için -0,001242. Bu aralıklar çoklu karşılaştırma için düzeltilmemiştir; 'bütün sonuçlar istatistiksel olarak aynıdır' veya 'interleaving BSC'yi sistematik kötüleştirir' denmemelidir.

%5 BER'de D=64 STOI, GE koşullarında yaklaşık 0,546–0,556 aralığındadır. Derinlik artışı bu kod ve kaynak temsilinde yüksek hata düzeyinin etkisini tamamen gidermemiştir. Bu kapsamda kod oranı/dalgaçık değiştirmek zorunlu bir devam adımı değildir; sonuçlar mevcut sistemin çalışma bölgesini göstermektedir.

## 7. Yazıma esas dar katkı cümlesi

Bu çalışma, sabit kaynak temsili ve BCH kodlaması altında bağımsız ve kümelenmiş bit hatalarını eşleştirilmiş deneylerle inceleyerek interleaving derinliğinin BER, konuşma anlaşılırlığı ve model tabanlı tamponlama gecikmesine etkisini ortaya koyar. Kaynak bozulması ayrı referansla gösterilir; kısa ve uzun kötü kanal durumları için farklı kalite–gecikme işletim noktaları raporlanır.

Yeni algoritma, fiziksel Rayleigh/AWGN doğrulaması, gerçek zamanlı gecikme ölçümü, yeni konuşma kodlayıcısı veya genel optimal derinlik iddiası kullanılmamalıdır.

## 8. Yakın literatüre göre konum

- Hsu ve Lee (ICASSP 2004), kısa BCH ve interleaving'i konuşma özniteliklerinin iletilmesi ve dağıtık konuşma tanıma için kullanıyor. Bizim değerlendirmemiz yeniden oluşturulan dalga biçiminin STOI/BER ölçümleri üzerindedir. Kaynak: https://scholars.lib.ntu.edu.tw/server/api/core/bitstreams/3fb9b195-213b-4838-897c-dfd7dc80c085/content
- Gomez ve diğerleri (Interspeech 2008), iLBC ve kümelenmiş paket kayıplarında interleaving, kalite ve anlaşılırlığı değerlendiriyor. Bizim modelimiz bit hatası ve standart blok interleaving içeriyor. Kaynak: https://www.isca-archive.org/interspeech_2008/gomez08_interspeech.pdf
- Al-Lawati, Alajaji ve Pimentel (2007 teknik rapor), bellekli ikili kanallarda RS kodlarının bit/sembol interleaving performansını ve gerekli derinliği inceliyor. Kaynak: https://mast.queensu.ca/~fady/TR/TR-GEC-QBC-Interleav07.pdf

Bu bir sistematik tarama veya daha önce yapılmamışlık garantisi değildir. Önceki sonuçlarla aynı veride sayısal üstünlük karşılaştırması yapılmadı. Çalışmanın katkısı sınırlı bir deneysel değerlendirmedir; bu kaynakların gösterdiği yerleşik interleaving ilkesini yeni bir buluş olarak sunmayacağız.

## 9. Mevcut çıktılar ve sonraki çalışma

- `verification.json`: deney bütünlüğü ve yeniden hesaplama sonuçları.
- `ge_gains_and_tradeoffs.csv`: 12 GE koşulu için kazanım, CI, BER azalması ve derinlik karşılaştırması.
- `exploratory_operating_map.csv`: açıkça keşifsel işletim noktaları.
- `BER_STOI_ranking_contrasts.csv`: sıralama farkları için konuşmacı düzeyinde karşılaştırmalar.
- `figures/`: PDF ve PNG olarak dört yeni sonuç şekli.
- `Results_Discussion_EN_v0_1.md`: sayısal bulgulara dayalı İngilizce sonuç/tartışma taslağı.

Bir sonraki aşama mevcut deneylerle yöntem ve makale metnini bütünleştirmek; kaynak künyelerini ve dergi biçimini tamamlamaktır. Yeni deney eklenmesine dair zorunlu bir hata bu kontrolde bulunmamıştır.
'''
    (out/'OMUJEST_Ana_Deney_Degerlendirme_v0_1.md').write_text(report,encoding='utf-8')
    results=f'''# Results and discussion — draft v0.1

This text describes the completed experiment. It requires integration with the Methods, related work and final figure numbering before submission.

## Experimental completeness and source reference

The experiment comprised 25,600 evaluations across 20 speakers, 20 channel realizations per speaker, four target raw bit error rates (0.005, 0.01, 0.02 and 0.05), four channel conditions and four interleaving depths (D=1, 4, 16 and 64). Each speaker contributed one five-second recording. The pilot speakers were excluded from the main experiment. Channel repetitions were first averaged within each speaker, and speakers were then weighted equally. The confidence intervals below are pointwise speaker bootstrap intervals rather than intervals treating all channel repetitions as independent speakers.

The noiseless source chain achieved a mean STOI of {source_stoi:.4f}, with speaker values ranging from {min(float(r['stoi']) for r in clean):.4f} to {max(float(r['stoi']) for r in clean):.4f}. The source representation retained only the level-one Haar approximation coefficients and applied fixed eight-bit quantization. Consequently, waveform distortion was present before channel errors were introduced. The noiseless source output was retained as a separate reference for interpreting channel-induced degradation. It should not be interpreted as a mathematical upper bound on the STOI metric.

## Independent and correlated errors

The independent BSC control showed no consistent intelligibility benefit from increasing the interleaving depth. At a target raw BER of 0.01, the mean STOI values were {float(S[(.01,0,1)]['stoi']):.4f}, {float(S[(.01,0,4)]['stoi']):.4f}, {float(S[(.01,0,16)]['stoi']):.4f} and {float(S[(.01,0,64)]['stoi']):.4f} for D=1, 4, 16 and 64, respectively. Small finite-sample differences remained; two unadjusted pointwise intervals across the tested BSC contrasts excluded zero in the negative direction. These observations do not establish statistical equivalence or a systematic adverse effect of interleaving.

The GE channels exhibited a substantially different response. With a mean bad-state duration of 16 transmitted bit intervals and target raw BER 0.01, increasing D from 1 to 64 raised mean STOI from {float(a['stoi']):.4f} to {float(b['stoi']):.4f}. The paired mean increase was {float(b['stoi_delta_D1']):.4f}, with a pointwise 95% speaker bootstrap interval of [{float(b['stoi_delta_D1_lo']):.4f}, {float(b['stoi_delta_D1_hi']):.4f}]. Decoded payload BER decreased from {float(a['decoded_ber']):.8f} to {float(b['decoded_ber']):.8f}, corresponding to a relative decrease of {100*(1-float(b['decoded_ber'])/float(a['decoded_ber'])):.2f}%. For each of the 12 GE conditions, all 20 speakers had a positive D=64 versus D=1 difference after averaging their channel repetitions. This finding applies to the evaluated source representation, code, speakers and channel parameters.

## Intelligibility and modeled buffering delay

The quality benefit of additional depth depended on the bad-state duration. At raw BER 0.01 and a mean bad-state duration of four bit intervals, D=16 achieved STOI {float(short16['stoi']):.4f}, compared with {float(short64['stoi']):.4f} at D=64. Thus, D=16 retained {100*(float(short16['stoi'])-float(S[(.01,4,1)]['stoi']))/(float(short64['stoi'])-float(S[(.01,4,1)]['stoi'])):.2f}% of the D=1-to-D=64 mean STOI increase, while reducing modeled extra block waiting time from 63 ms to 15 ms. This is a 48 ms reduction, or 76.19%, under the declared store-and-forward buffering model. The values are calculated from the nominal 62 kbit/s coded line rate and are not measurements of end-to-end implementation latency.

For the mean bad-state duration of 64 bit intervals at the same target raw BER, the mean STOI values at D=16 and D=64 were {float(S[(.01,64,16)]['stoi']):.4f} and {float(S[(.01,64,64)]['stoi']):.4f}. The additional depth therefore delivered a larger quality increment in this condition. A single preferred depth cannot be inferred independently of the channel memory and the permitted waiting time. The supplied operating map is an exploratory description of the smallest tested depth within a chosen mean-STOI gap from the best tested mean, not an online adaptive algorithm or a universal intelligibility threshold.

## BER and intelligibility need joint interpretation

A lower residual BER did not always imply a higher STOI. At a target raw BER of 0.005 and D=1, GE-16 produced decoded BER {float(S[(.005,16,1)]['decoded_ber']):.8f} and STOI {float(S[(.005,16,1)]['stoi']):.4f}, whereas GE-64 produced the higher decoded BER {float(S[(.005,64,1)]['decoded_ber']):.8f} together with the higher STOI {float(S[(.005,64,1)]['stoi']):.4f}. This illustrates the value of evaluating reconstructed speech in addition to bit-level reliability. Differences in the distribution of residual errors are a plausible explanation; the present result is not a direct measurement of the residual error run structure.

At target raw BER 0.05, D=64 attained STOI values between {min(float(S[(.05,b,64)]['stoi']) for b in [4,16,64]):.4f} and {max(float(S[(.05,b,64)]['stoi']) for b in [4,16,64]):.4f} over the GE channels. Increasing depth therefore did not restore the noiseless source quality in this high-error region. Overall, the results characterize useful operating points of an established source and channel coding chain. They support an empirical quality and modeled-delay assessment, rather than a claim of a new coding or interleaving principle.
'''
    (out/'Results_Discussion_EN_v0_1.md').write_text(results,encoding='utf-8')
    print(json.dumps(checked,indent=2))
    print('Reports, derived tables, English results draft and four PDF/PNG figures saved:',out)


if __name__=='__main__':main()
