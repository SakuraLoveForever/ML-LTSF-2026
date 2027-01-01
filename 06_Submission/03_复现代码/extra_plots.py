from figures import *
def forecast(ds,number):
    data=table(ds+'_curve')
    is_weather=(ds=='Weather')
    fields=['observation','DLinear','MS']+([] if is_weather or 'Autoformer' not in data[0] else ['Autoformer'])
    fig,a=plt.subplots(figsize=(8.5,3.1),layout='constrained')
    t=np.array([int(row['step']) for row in data])
    a.axvspan(-23,.5,color='#EBF2F7')
    a.axvline(.5,ls=':',color=SLATE,lw=1.25)
    grid(a)
    for label,col,lstyle,series,depth in zip(['观测值','DLinear','MS-MixLinear','Autoformer'],[INK,RUST,MINT,GOLD],['-','--','-','-.'],fields,[4,2,3,1]):
        v=np.array([float(row[series] or 'nan') for row in data])
        a.plot(t,v,color=col,ls=lstyle,lw=1.62 if series=='observation' else 1.32,label=label,zorder=depth)
    a.set_xticks([-23,0,12,24,36,48,60,72,84,96])
    a.set_xlim(-23,96)
    info=json.loads((G/('weather_case.json' if is_weather else 'ett_case.json')).read_text('utf8'))
    a.set_ylabel('气温（℃）' if is_weather else info['channel']+'（原始尺度）')
    a.set_xlabel('相对预测起点的采样步（阴影为历史，1 至 96 为预测）')
    a.legend(loc='lower center',bbox_to_anchor=(.5,1.0),ncol=4,columnspacing=1.8)
    save(fig,number+'_'+ds.lower()+'_forecast')
def gate_plot():
    rows=table('weather_gates')
    labels=[r['field'] for r in rows]
    gate=np.array([float(r['gate']) for r in rows])
    slopes=np.array([[float(r[x]) for x in labels] for r in table('weather_jacobian')])
    fig,(a,b)=plt.subplots(1,2,figsize=(9.1,5.02),gridspec_kw={'width_ratios':[1,2.3]},layout='constrained')
    k=np.arange(len(labels))
    a.barh(k,gate,height=.67,color=[MINT if t>=0 else RUST for t in gate])
    a.set(yticks=k,yticklabels=labels,ylim=(20.5,-.5),xlabel='各输出门系数')
    a.axvline(0,color=INK,lw=.68);a.xaxis.set_major_locator(MaxNLocator(4));grid(a,'x')
    heading(a,'a   学得的门系数')
    heading(b,'b   通道修正对各初步预测的局部敏感度')
    im=b.imshow(slopes,cmap='GnBu',vmin=0,aspect='auto',interpolation='nearest')
    b.set(xticks=k,xticklabels=labels,yticks=k,yticklabels=labels,xlabel='输入通道',ylabel='输出通道')
    b.tick_params(axis='x',labelrotation=90)
    for ax in (a,b):ax.tick_params(labelsize=8.75)
    fig.colorbar(im,ax=b,shrink=.87,pad=.025,format='%.3f')
    save(fig,'09_channel')
def projections():
    fig,axs=plt.subplots(1,2,figsize=(8.4,2.91),layout='constrained')
    mats=[np.loadtxt(G/('ETTh2_'+branch+'.csv'),delimiter=',',skiprows=1) for branch in ['Trend','Seasonal']]
    lim=np.percentile(np.abs(np.stack(mats)),99)
    for a,v,title in zip(axs,mats,['a   趋势投影','b   残差投影']):
        heading(a,title)
        im=a.imshow(v,aspect='auto',cmap=cmap,vmin=-lim,vmax=lim,interpolation='nearest',extent=(-335.5,.5,96.5,.5))
        a.set(xticks=[-335,-240,-168,-96,0],yticks=[1,24,48,72,96],ylabel='预测步',xlabel='相对最后观测的小时数')
    fig.colorbar(im,ax=axs,shrink=.84,pad=.023,format='%.2f',extend='both')
    save(fig,'12_linear')
def freqloss():
    summary=table('comparison')
    fig,ax=plt.subplots(figsize=(7.9,2.8),layout='constrained')
    for i,ds in enumerate(['ETTh1','ETTh2','ETTm1','Weather']):
        z=[100*(1-float(r['freq_loss_MSE'])/float(r['MS_MixLinear_mse'])) for r in summary if r['dataset']==ds]
        ax.bar(np.arange(4)+(.187*(i-1.5)),z,.168,color=palette[i],label=ds)
    ax.axhline(0,color=INK,lw=.9)
    ax.set(xticks=range(4),xticklabels=['96 步','192 步','336 步','720 步'],ylabel='MSE 降幅（%）',ylim=(-.67,12.5))
    ax.legend(ncol=2,loc='upper right')
    grid(ax)
    save(fig,'13_loss')
def extra():
    gate_plot()
    forecast('Weather','10')
    forecast('ETTh2','11')
    projections()
    freqloss()
if __name__=='__main__':
    extra()
