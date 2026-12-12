"""Rebuild Figure 6 from verified speaker-level summaries."""
import argparse,json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

BASE=Path(__file__).resolve().parent
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--analysis',type=Path,default=BASE)
parser.add_argument('--out',type=Path,default=BASE.parents[1]/'figures')
args=parser.parse_args()
data=json.loads((args.analysis/'summary_R1_C4.json').read_text())
rows=[r for r in data['condition_summaries'] if r['target_ber']==.005]
rows.sort(key=lambda r:r['bad_mean'])
out=args.out;out.mkdir(parents=True,exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10.5,
    'axes.titlesize':11,'axes.labelsize':10.5,'xtick.labelsize':10,'ytick.labelsize':9.5,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.75,
    'pdf.fonttype':42,'ps.fonttype':42,'svg.fonttype':'none'})
fig,axes=plt.subplots(2,2,figsize=(7.2,4.6),layout='constrained')
spec=[('decoded_ber',1000,'(a) Decoded payload BER','BER (×10⁻³)',3),
      ('stoi',1,'(b) Speech intelligibility','STOI',4),
      ('corrupted_frame_pct',1,'(c) Frames with residual errors','20 ms frames (%)',2),
      ('msb_errors',1,'(d) Residual sign-bit errors','MSB errors per 5 s',2)]
colors=['#D8941B','#AE4348']
for ax,(metric,scale,title,label,places) in zip(axes.flat,spec):
    values=np.array([r[metric]*scale for r in rows])
    lows=np.array([r[metric+'_lo']*scale for r in rows])
    highs=np.array([r[metric+'_hi']*scale for r in rows])
    ax.set_axisbelow(True);ax.yaxis.grid(True,color='#E7E7E7',linewidth=.6)
    ax.bar([0,1],values,color=colors,width=.52,zorder=2)
    ax.errorbar([0,1],values,yerr=[values-lows,highs-values],fmt='none',
                ecolor='#252525',elinewidth=.9,capsize=3,capthick=.9,zorder=3)
    top=max(highs)*1.19
    ax.set_ylim(0,top)
    for i,(v,h) in enumerate(zip(values,highs)):
        ax.text(i,h+top*.027,f'{v:.{places}f}',ha='center',va='bottom',fontsize=10)
    ax.set_xticks([0,1],['GE–16','GE–64'])
    ax.set_title(title,loc='left',pad=7)
    ax.set_ylabel(label)
    ax.set_xlim(-.65,1.65)
for extension in ['png','pdf','svg']:
    fig.savefig(out/f'Figure_6_Ranking_Difference.{extension}',dpi=300,
                metadata={'Creator':'Matplotlib; verified R1 C4 diagnostics'} if extension in ['pdf','svg'] else {})
plt.close(fig)
print('Figure 6 exported as PNG, PDF and SVG from verified condition means and 95% speaker bootstrap intervals.')
