"""Render the figures used in the course report from audited tables and held-out examples."""
from pathlib import Path
import csv, json, math, os
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager as fm
from matplotlib import colors as mc
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle
from matplotlib.ticker import MaxNLocator, FormatStrFormatter
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parent
G=ROOT/'generated'
F=G/'figures'
F.mkdir(exist_ok=True,parents=True)
BLUE='#163F69'; MINT='#007C78'; INK='#172C40'; RUST='#B1472D'
GOLD='#A7691D'; SOFT='#8296AA'; SLATE='#405B70'; LIGHT='#DBE6EE'
palette=[BLUE,MINT,RUST,GOLD]
cmap=mc.LinearSegmentedColormap.from_list('diverge',[RUST,'#FBEEE9','#FAFBFC','#D5ECE9',MINT])
avail={x.name for x in fm.fontManager.ttflist}
font=next((f for f in ['Microsoft YaHei','Noto Sans CJK SC','Noto Sans SC','SimHei','PingFang SC'] if f in avail),'DejaVu Sans')
mpl.rcParams.update({'font.family':font,'font.size':10.1,'text.color':INK,'axes.labelcolor':SLATE,
 'axes.unicode_minus':False,'axes.linewidth':0.65,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#B0C3D0','axes.titleweight':'bold','axes.titlesize':11,'axes.titlepad':10,
 'legend.frameon':False,'xtick.color':SLATE,'ytick.color':SLATE,'xtick.labelsize':9.4,'ytick.labelsize':9.4,
 'xtick.major.size':3,'ytick.major.size':3,'legend.fontsize':9.2,'pdf.fonttype':42,'savefig.facecolor':'white'})
def table(fn):
    with (G/(fn+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))
def save(fig,name):
    fig.canvas.draw()
    fig.savefig(F/(name+'.png'),dpi=320,bbox_inches='tight',pad_inches=.055)
    plt.close(fig)
def grid(ax,axis='y'):
    ax.grid(True,axis=axis,color=LIGHT,lw=.65)
    ax.set_axisbelow(True)
def heading(a,s):
    a.set_title(s,loc='left',color=BLUE)
def flow():
    fig,ax=plt.subplots(figsize=(7.5,3.64))
    ax.set(xlim=(0,100),ylim=(0,51));ax.axis('off')
    def node(x,y,w,h,label,fill='#EBF2F8',edge=BLUE):
        ax.add_patch(FancyBboxPatch((x-w/2,y-h/2),w,h,boxstyle='round,pad=0.16,rounding_size=0.85',facecolor=fill,edgecolor=edge,lw=.85))
        ax.text(x,y,label,ha='center',va='center',fontsize=9.5,color=edge,linespacing=1.33)
    def link(x1,y1,x2,y2):
        ax.add_patch(FancyArrowPatch((x1,y1),(x2,y2),arrowstyle='-|>',mutation_scale=9,lw=.95,color=SLATE,shrinkA=1.3,shrinkB=1.2))
    def label(x,y,s):
        ax.text(x,y,s,ha='left',va='center',weight='bold',color=INK,fontsize=11)
    label(0,48,'DLinear    /    每个变量单独预测')
    node(7,39,13,8,'历史输入');node(30,39,21,8,'25 点滑动平均')
    node(59,39,27,8,'趋势与残差分别投影');node(89,39,20,8,'相加得到预测')
    for x1,x2 in [(13.5,19.5),(40.5,45.5),(72.5,79)]: link(x1,39,x2,39)
    ax.axhline(31,color=LIGHT,lw=1.2)
    label(0,27,'MS-MixLinear    /    窗口内处理与预测后的跨变量修正')
    node(7,12,13,10,'输入\nRevIN')
    node(26,12,15,10,'多尺度\n滑动平均')
    node(49,19,20,7,'趋势投影')
    node(49,5,20,8,'残差滤波\n与线性投影')
    node(66,12,6,6,'+')
    node(78,12,12,10,'门控\n修正','#E1F2EF',MINT)
    node(93.5,12,11,10,'还原\n尺度')
    link(13.5,12,18.5,12)
    for y in [19,5]:
        link(33.5,12,39,y)
        link(59,y,63,12)
    link(69,12,72,12);link(84,12,88,12)
    save(fig,'01_architecture')
def windows():
    rows=table('weather_windows')
    fig,aa=plt.subplots(1,2,figsize=(7.9,2.8),layout='constrained')
    for a,key,title,yl in zip(aa,['temp','z'],['a   实测气温','b   按各自窗口中心化并缩放'],['气温（℃）','标准化数值']):
        for m,c,ls in [('1',BLUE,'-'),('7',RUST,'--')]:
            vals=[float(r[key]) for r in rows if r['month']==m]
            a.plot(np.arange(336)/6,vals,lw=1.5,color=c,ls=ls,label=m+' 月')
        grid(a);heading(a,title)
        a.set(xlim=(0,56),xticks=[0,12,24,36,48,56],xlabel='距窗口起点（小时）',ylabel=yl)
        if key=='temp': a.legend(ncol=2,loc='upper center',handlelength=1.8,columnspacing=1);a.margins(y=.24)
        else:a.axhline(0,lw=.7,color=SOFT,ls=':')
    save(fig,'02_revin')
def freq():
    rows=table('weather_windows')
    y=np.array([float(r['z']) for r in rows if r['month']=='7'])
    def smooth(x,L):return np.convolve(np.pad(x,L//2,mode='edge'),np.ones(L)/L,mode='valid')
    trend=sum(smooth(y,l) for l in (13,25,49))/3
    s=y-trend
    fft=np.fft.rfft(s)
    ft=fft.copy()
    ft[84:]=0
    alpha=1/(1+np.exp(2))
    recon=np.fft.irfft(ft,n=len(s))
    fig,aa=plt.subplots(1,2,figsize=(8.05,2.83),layout='constrained')
    a=aa[0];heading(a,'a   7 月样本的残差频谱')
    a.axvspan(83.5,168,color='#FAE9DF',label='低通支路置零区')
    a.plot(abs(fft)/336,color=BLUE,lw=1.2)
    a.axvline(83.5,color=RUST,lw=1,ls='--')
    a.set(xlabel='频点序号 k',xlim=(0,168),xticks=[0,42,84,126,168],ylabel='频谱幅值 / 336')
    a.legend(loc='upper right',handlelength=1);grid(a)
    a=aa[1];heading(a,'b   频域支路在初始化时的作用')
    a.plot([0,83,84,168],[1,1,0,0],drawstyle='steps-post',color=SOFT,lw=2,ls='--',label='低通支路')
    a.plot([0,83,84,168],[1,1,1-alpha,1-alpha],drawstyle='steps-post',color=MINT,lw=2.2,label='融合输出')
    a.text(125,.77,'0.881',color=MINT,fontsize=10,ha='center')
    a.set(xlabel='频点序号 k',ylabel='相对输入的增益',xticks=[0,42,84,126,168],xlim=(0,168),ylim=(-.05,1.1),yticks=[0,.25,.5,.75,1]);grid(a)
    a.legend(loc='lower left',handlelength=2.1)
    save(fig,'03_frequency')
def compare():
    rows=table('comparison')
    fig,a=plt.subplots(figsize=(7.2,2.57),layout='constrained')
    vals=np.array([float(r['MSE_reduction_pct']) for r in rows]).reshape(4,4)
    a.imshow(vals,aspect='auto',cmap=cmap,norm=mc.TwoSlopeNorm(vmin=-20,vcenter=0,vmax=20))
    for i in range(4):
        for j in range(4):
            z=vals[i,j];a.text(j,i,f'{z:+.2f}%',ha='center',va='center',fontsize=11,color='white' if abs(z)>14 else INK)
    a.set(xticks=range(4),yticks=range(4),xticklabels=['96 步','192 步','336 步','720 步'],yticklabels=['ETTh1','ETTh2','ETTm1','Weather'])
    a.xaxis.tick_top();a.tick_params(length=0,pad=6)
    for s in a.spines.values():s.set_visible(False)
    for i in range(3):
        a.axhline(i+.5,color='white',lw=2.3);a.axvline(i+.5,color='white',lw=2.3)
    save(fig,'04_main')
def ablation():
    rows=table('three_seeds')
    fig,axs=plt.subplots(1,2,figsize=(8.1,3.18),layout='constrained')
    arms=['DLinear','DLinear_A','DLinear_B','MS_MixLinear']
    for idx,(ax,ds) in enumerate(zip(axs,['Weather','ETTh2'])):
        subset=[r for r in rows if r['dataset']==ds]
        heading(ax,('a   ' if idx==0 else 'b   ')+ds+'   /   三次训练')
        for i,key in enumerate(arms):
            yy=np.array([float(r[key]) for r in subset])
            err=np.array([float(r[key+'_sd']) for r in subset])
            ax.errorbar(np.arange(4)+(i-1.5)*.12,yy,yerr=err,marker=['o','^','s','D'][i],markersize=4,lw=.95,ls='none',capsize=2.1,color=[BLUE,GOLD,RUST,MINT][i])
        ax.set(xlim=(-.5,3.5),xticks=range(4),xticklabels=[96,192,336,720],xlabel='预测长度（步）',ylabel='测试 MSE')
        grid(ax);ax.yaxis.set_major_locator(MaxNLocator(5))
    items=[Line2D([0],[0],marker=m,color=c,ls='none',markersize=5) for m,c in zip(['o','^','s','D'],[BLUE,GOLD,RUST,MINT])]
    axs[0].legend(items,['DLinear','只加 A','只加 B','A + B'],loc='upper left',ncol=2,columnspacing=.5,handletextpad=0,fontsize=8.4)
    save(fig,'05_ablation')
def cost():
    rows=table('comparison')
    tab=table('efficiency')
    row=next(x for x in rows if x['dataset']=='Weather' and x['H']=='96')
    fig,axs=plt.subplots(1,2,figsize=(8.45,3.18),layout='constrained')
    a,b=axs;heading(a,'a   Weather 96 步的误差与耗时')
    shifts={'Autoformer':(58,.279),'Linear':(2.85,.211),'DLinear':(4.4,.151),'RLinear':(8.4,.199),'NLinear':(6.3,.234),'MS_MixLinear':(14,.171)}
    for item in tab:
        if item['dataset']!='Weather' or int(item['pred_len'])!=96:continue
        k=item['model'];x=float(item['s_per_epoch_last']);y=float(row[k+'_mse'])
        c=MINT if k=='MS_MixLinear' else (RUST if k=='Autoformer' else BLUE)
        a.scatter([x],[y],s=34,color=c,zorder=4,edgecolor='white',linewidth=.5)
        a.annotate(k.replace('_','-'),(x,y),xytext=shifts[k],textcoords='data',color=c,
            ha='right' if k=='Autoformer' else 'left',fontsize=8.6,arrowprops=dict(arrowstyle='-',color=SOFT,lw=.6))
    a.set_xscale('log');a.set_xlim(2.45,75);a.set_xticks([3,5,10,20,40,60],labels=['3','5','10','20','40','60']);a.minorticks_off();a.set_ylim(.138,.318);a.set(ylabel='测试 MSE',xlabel='第 2 轮用时（秒，对数轴）');grid(a)
    heading(b,'b   固定预测 96 步，改变历史长度')
    tab=table('lookback')
    for model,c,marker in [('DLinear',BLUE,'o'),('MS_MixLinear',MINT,'s')]:
        sel=sorted([(int(r['L']),float(r['MSE'])) for r in tab if r['model']==model and r['H']=='96' and r['dataset']=='Weather'])
        x,y=zip(*sel)
        b.plot(x,y,marker=marker,lw=1.65,color=c,label=model.replace('_','-'),ms=4)
    b.set(xticks=[96,192,336,512],xlabel='历史长度（步）',ylabel='测试 MSE')
    b.legend(loc='upper right',fontsize=8.7);grid(b)
    save(fig,'06_cost')
def correlations():
    rows=table('weather_correlations')
    fields=['气压','气温','位温','露点','湿度','密度']
    v=np.array([[float(value) for value in list(row.values())[1:]] for row in rows])
    fig,(a,b)=plt.subplots(1,2,figsize=(8.7,3.54),gridspec_kw={'width_ratios':[1.08,.92]},layout='constrained')
    heading(a,'a   训练段内 6 个气象变量的相关性')
    a.imshow(v,vmin=-1,vmax=1,cmap=cmap,aspect='auto')
    for i in range(6):
        for j in range(6):
            a.text(j,i,f'{v[i,j]:.3f}',ha='center',va='center',fontsize=8.2,color='white' if abs(v[i,j])>.79 else INK)
    a.set(xticks=range(6),yticks=range(6),yticklabels=fields,xticklabels=fields)
    a.tick_params(length=0,pad=4)
    for s in a.spines.values():s.set_visible(False)
    heading(b,'b   加入通道修正后的 MSE 降幅')
    a2=table('module_pairs')
    subset=[r for r in a2 if r['change']=='Mix' and r['dataset']=='Weather']
    x=np.arange(4); y=[float(r['MSE_reduction_pct']) for r in subset]
    b.bar(x,y,color=MINT,width=.53)
    for i,z in enumerate(y):b.text(i,z+.17,f'{z:.2f}%',ha='center',va='bottom',fontsize=9.5)
    b.set(xticks=x,xticklabels=[96,192,336,720],xlabel='预测长度（步）',ylabel='相对仅用 A 的降幅（%）',ylim=(0,7.6));grid(b)
    save(fig,'07_weather')
def switches():
    rows=table('factorial')
    fig,axs=plt.subplots(1,3,figsize=(8.35,2.9),layout='constrained')
    for a,comp,title in zip(axs,['revin','ms','ff'],['a   RevIN','b   多尺度平均','c   频域滤波']):
        heading(a,title)
        for i,metric in enumerate(['MAE','MSE']):
            z=sorted(float(r[metric+'_pct']) for r in rows if r['component']==comp)
            col=BLUE if i==0 else MINT
            x=np.arange(len(z))
            a.plot(x,z,color=col,lw=1.65,ls='--' if i==0 else '-',label=metric)
        a.axhline(0,color=RUST,lw=.8);grid(a)
        a.set(xticks=[0,31,63],xticklabels=[1,32,64],xlabel='按降幅分别排序')
        a.yaxis.set_major_locator(MaxNLocator(5))
        if comp=='revin':a.set_ylabel('误差相对降幅（%）');a.legend(loc='upper left')
    save(fig,'08_switches')
def base():
    print('figure font',font,flush=True)
    assert font!='DejaVu Sans'
    flow()
    windows()
    freq()
    compare()
    ablation()
    cost()
    correlations()
    switches()
    print(len(list(F.glob('*.png'))),'figures')
if __name__=='__main__':base()
