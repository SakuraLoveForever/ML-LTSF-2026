"""Recompute the paper comparison and ablation chart from the archived tables."""
from pathlib import Path
from statistics import mean, median
import csv, json, sys
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib import font_manager
from matplotlib.ticker import MaxNLocator
BASE=Path(__file__).resolve().parent
DATA=BASE/'source/02_Experiments' if (BASE/'source').exists() else BASE
DST=BASE/'generated' if (BASE/'source').exists() else BASE
DST.mkdir(exist_ok=True)
def read(path):
    with path.open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def write(file,rows):
    with (DST/file).open('w',encoding='utf-8-sig',newline='') as fp:
        writer=csv.DictWriter(fp,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
records=read(DATA/'all_results.csv')
paper=read((BASE/'source' if (BASE/'source').exists() else BASE)/'paper_table2.csv')
main={(x['dataset'],x['pred_len'],x['arm']):x for x in records if x['phase']=='main'}
assert len(main)==96 and len(paper)==64
ref=[]
for x in paper:
    r=main[x['dataset'],x['pred_len'],x['model']]
    assert r['seed']=='2021' and r['seq_len']=='336'
    ref.append(dict(dataset=x['dataset'],H=x['pred_len'],model=x['model'],seed=r['seed'],
        L_paper=x['paper_seq_len'],L_group=r['seq_len'],MSE_paper=x['paper_mse'],MSE_group=r['mse'],
        delta_MSE=float(r['mse'])-float(x['paper_mse']),MAE_paper=x['paper_mae'],MAE_group=r['mae'],
        delta_MAE=float(r['mae'])-float(x['paper_mae']),run_id=r['run_id']))
write('baseline_reproduction.csv',ref)
delta=[abs(x['delta_MSE']) for x in ref if x['model']=='DLinear']
print('DLinear 16 tasks, median/max absolute difference:',median(delta),max(delta))
s={(x['dataset'],int(x['pred_len']),x['arm'],int(x['seed'])):float(x['mse']) for x in records if x['phase'] in ['ablation','seeds']}
assert len(s)==192
tasks=['ETTh1','ETTh2','ETTm1','Weather']
horizons=[96,192,336,720]
arms=['DLinear_A','DLinear_B','MS_MixLinear']
gains=[]
for ds in tasks:
    for h in horizons:
        b=[s[ds,h,'DLinear',k] for k in range(2021,2024)]
        for m in arms:
            a=[s[ds,h,m,k] for k in range(2021,2024)]
            gains.append(dict(dataset=ds,H=h,arm=m,baseline_mean=mean(b),variant_mean=mean(a),
                    reduction_pct=(1-mean(a)/mean(b))*100,paired_wins=sum(x<y for x,y in zip(a,b)),
                    delta_2021=a[0]-b[0],delta_2022=a[1]-b[1],delta_2023=a[2]-b[2]))
write('ablation_gain.csv',gains)
for ds in tasks:
    print(ds,[(a,sum(r['paired_wins'] for r in gains if r['arm']==a and r['dataset']==ds),
                   sum(r['reduction_pct']>0 for r in gains if r['arm']==a and r['dataset']==ds)) for a in arms])
font=next(k for k in ['Microsoft YaHei','Noto Sans CJK SC','SimHei','PingFang SC'] if k in {f.name for f in font_manager.fontManager.ttflist})
mpl.rcParams.update({'font.family':font,'font.size':11,'axes.unicode_minus':False})
fig,axes=plt.subplots(2,2,figsize=(8.15,7.35))
fig.subplots_adjust(left=.085,bottom=.056,right=.99,top=.882,hspace=.32,wspace=.24)
colors=['#264F76','#B55334','#00776D']
for ax,ds in zip(axes.flat,tasks):
    data=[v for v in gains if v['dataset']==ds]
    values=[v['reduction_pct'] for v in data]
    lo=min(values+[0]);hi=max(values+[0]);gap=hi-lo
    ax.set_xlim(lo-.26*gap,hi+.22*gap)
    ax.set_ylim(3.54,-.54)
    ax.set_title(ds,loc='left',fontweight='bold',fontsize=12,color='#183349')
    ax.set_yticks(range(4),labels=[str(k)for k in horizons])
    ax.axvline(0,color='#606A72',lw=.85,zorder=1)
    ax.tick_params(length=0,labelsize=9.9,pad=4)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.grid(axis='x',color='#DDE4E8',lw=.65)
    ax.set_axisbelow(True)
    for sp in ax.spines.values():sp.set_visible(False)
    for k,r in enumerate(data):
        y=k//3+(k%3-1)*.248
        x=r['reduction_pct']
        ax.barh(y,x,.195,color=colors[k%3],zorder=3)
        ax.text(x+(.015 if x>=0 else -.015)*gap,y,f'{x:+.2f}',ha='left' if x>=0 else 'right',
                va='center',fontsize=9.2,color='#152F43')
fig.legend(handles=[Patch(facecolor=c,label=l) for c,l in zip(colors,['仅 A','仅 B','A+B'])],loc='upper center',
           ncol=3,bbox_to_anchor=(.52,.99),frameon=False,fontsize=11)
fig.savefig(DST/'ablation_gain.png',dpi=320,facecolor='white')
plt.close(fig)
