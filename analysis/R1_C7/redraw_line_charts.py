"""Reviewer 1 C7: redraw Figures 2–5 from unchanged full-precision means.

No simulation or confidence-interval calculation is performed. Curves use
thin lines and distinct markers, with no interval shading or error bars.
"""
import argparse,csv,hashlib,json,subprocess
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator,ScalarFormatter,LogLocator,NullFormatter
import numpy as np

BASE=Path(__file__).resolve().parent
FIGURES={2:'Figure_2_BER',3:'Figure_3_STOI',4:'Figure_4_Segmental_SNR',5:'Figure_5_Quality_Delay'}
DEPTHS=[1,4,16,64]
CHANNELS=[0,4,16,64]
TARGETS=[.005,.01,.02,.05]
COLORS=['#0072B2','#009E73','#D8941B','#AE4348']
MARKERS=['o','s','^','D']
STYLES=['solid',(0,(5,2)),(0,(4,1.7,1,1.7)),(0,(1.2,1.8))]


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source',type=Path,required=True,help='S1 root containing data/')
    p.add_argument('--out',type=Path,default=BASE/'figures')
    p.add_argument('--analysis',type=Path,default=BASE/'analysis')
    args=p.parse_args();args.out.mkdir(parents=True,exist_ok=True);args.analysis.mkdir(parents=True,exist_ok=True)
    source=args.source/'data/main_summary_full_precision.csv'
    source_only=args.source/'data/source_only_full_precision.csv'
    rows=list(csv.DictReader(source.open()))
    assert len(rows)==64
    data={}
    for row in rows:
        key=(float(row['target_ber']),int(row['bad_mean']),int(row['depth']))
        assert key not in data and int(row['independent_speakers'])==20 and int(row['repeats_per_speaker'])==20
        data[key]=row
    assert set(data)=={(p,l,d) for p in TARGETS for l in CHANNELS for d in DEPTHS}
    clean=list(csv.DictReader(source_only.open()));assert len(clean)==20
    ref={m:float(np.mean([float(r[m]) for r in clean])) for m in ['stoi','segsnr_db']}
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,
        'axes.titlesize':10.5,'axes.labelsize':10,'xtick.labelsize':9,'ytick.labelsize':9,
        'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
        'xtick.major.width':.65,'ytick.major.width':.65,'xtick.major.size':3,'ytick.major.size':3,
        'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none',
        'savefig.facecolor':'white','figure.facecolor':'white'})
    points=[];details=[]
    for number in [2,3,4,5]:
        metric={2:'decoded_ber',3:'stoi',4:'segsnr_db',5:'stoi'}[number]
        fig,axes=plt.subplots(2,2,figsize=(7.2,4.8),sharey=True)
        fig.subplots_adjust(left=.11,right=.985,bottom=.18,top=.94,wspace=.17,hspace=.43)
        handles=[]
        for panel,ax in enumerate(axes.flat):
            ax.set_axisbelow(True);ax.grid(axis='y',which='major',color='#E5E5E5',linewidth=.5)
            if number==2:
                ax.set_yscale('log');ax.set_ylim(1e-6,1e-1)
                ax.yaxis.set_major_locator(LogLocator(base=10,numticks=6))
                ax.yaxis.set_minor_locator(NullLocator())
            elif number in [3,5]:ax.set_ylim(.4,.92);ax.set_yticks([.4,.5,.6,.7,.8,.9])
            else:ax.set_ylim(-6,13);ax.set_yticks([-5,0,5,10])
            if number in [3,4,5]:
                ax.axhline(ref[metric],color='#777777',linewidth=.75,linestyle=(0,(7,3)),zorder=1)
            if number!=5:
                length=CHANNELS[panel]
                title='Independent BSC' if length==0 else f'GE: L = {length}'
                ax.set_title(f'({chr(97+panel)}) {title}',loc='left',pad=7)
                ax.set_xscale('log');ax.set_xlim(.0044,.057)
                ax.set_xticks(TARGETS,labels=['0.5','1','2','5']);ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xlabel('Target raw BER (%)')
                if panel%2==0:ax.set_ylabel({2:'Decoded payload BER',3:'STOI',4:'Segmental SNR (dB)'}[number])
                specs=[(d,[(p,length,d) for p in TARGETS],f'D = {d}') for d in DEPTHS]
            else:
                target=TARGETS[panel]
                ax.set_title(f'({chr(97+panel)}) Target raw BER = {100*target:g}%',loc='left',pad=7)
                ax.set_xlim(-3,66);ax.set_xticks([0,3,15,63]);ax.xaxis.set_minor_locator(NullLocator())
                ax.set_xlabel('Modeled extra block wait (ms)')
                if panel%2==0:ax.set_ylabel('STOI')
                specs=[(l,[(target,l,d) for d in DEPTHS],('BSC' if l==0 else f'GE–{l}')) for l in CHANNELS]
            for j,(series,keys,label) in enumerate(specs):
                x=np.array([k[2]-1 if number==5 else k[0] for k in keys],dtype=float)
                y=np.array([float(data[k][metric]) for k in keys])
                assert np.isfinite(y).all() and (number!=2 or (y>0).all())
                line,=ax.plot(x,y,color=COLORS[j],linewidth=1.0,linestyle=STYLES[j],
                    marker=MARKERS[j],markersize=4.4,markerfacecolor='white',markeredgewidth=.85,
                    label=label,zorder=3+j)
                if panel==0:handles.append(line)
                for key,xx,yy in zip(keys,x,y):
                    points.append(dict(figure=number,panel=panel+1,series=label,target_ber=key[0],
                        bad_mean=key[1],depth=key[2],metric=metric,x=float(xx),mean=float(yy),
                        lower_95=float(data[key][metric+'_lo']),upper_95=float(data[key][metric+'_hi'])))
                assert np.array_equal(line.get_xdata(),x) and np.array_equal(line.get_ydata(),y)
            # Shaded collections, interval whiskers and jitter are absent.
            assert not ax.collections and not ax.containers
        if number in [3,4,5]:handles.append(Line2D([],[],color='#777777',linewidth=.75,linestyle=(0,(7,3)),label='Source-only mean'))
        fig.legend(handles=handles,loc='lower center',bbox_to_anchor=(.54,.015),ncol=len(handles),
                   frameon=False,fontsize=9.2,handlelength=2.1,columnspacing=1.5,handletextpad=.5)
        stem=args.out/FIGURES[number]
        for ext in ['pdf','svg','png']:
            metadata={'Creator':'Matplotlib; R1 C7 from unchanged full-precision condition means'} if ext in ['pdf','svg'] else {}
            fig.savefig(stem.with_suffix('.'+ext),dpi=450,metadata=metadata)
        # Store every plotted mean/CI without recomputing any statistical output.
        details.append(dict(figure=number,file=stem.name,panels=4,curves=16,mean_points=64,
            line_width_pt=1.0,markers=MARKERS,marker_size_pt=4.4,shaded_collections=0,
            errorbar_containers=0,source_only_reference=ref.get(metric) if number!=2 else None,
            canvas_inches=[7.2,4.8]))
        plt.close(fig)
        command=['inkscape',str(stem.with_suffix('.svg')),'--export-area-page','--export-type=emf',
                 '--export-filename='+str(stem.with_suffix('.emf'))]
        subprocess.run(command,check=True,capture_output=True)
    assert len(points)==256
    csv_write(args.analysis/'plot_points_R1_C7.csv',points)
    summary=dict(scope='Presentation-only redraw of Figures 2–5',
        input_summary_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        input_source_only_sha256=hashlib.sha256(source_only.read_bytes()).hexdigest(),
        unique_condition_rows=64,plot_point_occurrences=256,
        all_plotted_means_exactly_equal_input=True,no_simulation_rerun=True,
        no_confidence_interval_recalculation=True,
        uncertainty='STOI condition intervals retained in Table A2; all metric intervals remain in S1 full-precision CSV',
        source_only_means=ref,figures=details,environment=dict(matplotlib=matplotlib.__version__,numpy=np.__version__))
    (args.analysis/'plot_validation_R1_C7.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':main()
