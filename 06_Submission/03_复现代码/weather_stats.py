from pathlib import Path
import json
import numpy as np
import pandas as pd
from itertools import product
from audit import OUT,BASE,ROOT,DSETS,HORIZONS
w=pd.read_csv(ROOT/'dataset/weather.csv')
t=pd.to_datetime(w.date)
train=w.iloc[:36887,1:]
print('date span',t.iloc[0],t.iloc[-1])
sentinel=train.eq(-9999)
print('Sentinel counts',sentinel.sum()[sentinel.any()].to_dict())
print('all anomalies',int(w.eq(-9999).sum().sum()),'unique rows',int(sentinel.any(axis=1).sum()))
print('time jumps',t.diff().value_counts())
for index in [0,36886,36887,42156,42157,52695]:
    print(index,t[index])
C=['p (mbar)','T (degC)','Tpot (K)','Tdew (degC)','rh (%)','rho (g/m**3)']
diagnostics=train[C].corr()
diagnostics.to_csv(OUT/'weather_correlations.csv',encoding='utf-8-sig')
print(diagnostics.round(3))
daily=[]
for m in [1,7]:
    sub=w.loc[(t.dt.year==2020)&(t.dt.month==m),'T (degC)'].iloc[:336].to_numpy()
    mu=sub.mean()
    sig=(sub.var()+1e-5)**0.5
    print(m,'first 336',mu,sig,sub[0],(sub[0]-mu)/sig)
    daily.extend(dict(month=m,idx=i,temp=x,z=(x-mu)/sig) for i,x in enumerate(sub))
pd.DataFrame(daily).to_csv(OUT/'weather_windows.csv',index=False)
st=w[['T (degC)','rh (%)','p (mbar)']]
print([(len(part),part.mean().round(3).tolist(),part.std(ddof=0).round(3).tolist()) for part in [st.iloc[:36887],st.iloc[36887:42157],st.iloc[42157:]]])
split=[]
for s,e,name in [(0,36887,'train'),(36887,42157,'valid'),(42157,len(w),'test')]:
    sub=w.iloc[s:e]
    for field in w.columns[1:]:
        arr=sub[field]
        split.append(dict(part=name,start=t.iloc[s],end=t.iloc[e-1],variable=field,rows=len(sub),missing=arr.isna().sum(),sentinel=(arr==-9999).sum(),mean=arr.mean(),sd=arr.std(ddof=0),minimum=arr.min(),maximum=arr.max()))
pd.DataFrame(split).to_csv(OUT/'weather_split.csv',index=False,encoding='utf-8-sig')
for h in HORIZONS:
    idx=pd.read_csv(BASE/f'sample_order/sample_order_Weather_sl336_pl{h}.csv')
    n=len(idx)
    assert n==10539-h+1
    for k,j in [('input_start',41821),('target_start',42157),('target_end',42157+h-1)]:
        assert np.array_equal(pd.to_datetime(idx[k]).values,t.iloc[j:j+n].values)
    print(h,n)
log=pd.read_csv(BASE/'all_results.csv',low_memory=False)
matrix=log.loc[(log.phase=='switches')&(log.chmix==0)]
assert len(matrix)==128
contrasts=[]
for key in ('revin','ms','ff'):
    joint=['dataset','seq_len','pred_len','seed','lr','bs']+[k for k in ('revin','ms','ff') if k!=key]
    matched=matrix.loc[matrix[key]==0].merge(matrix.loc[matrix[key]==1],on=joint,validate='one_to_one')
    assert len(matched)==64
    for _,r in matched.iterrows():
        contrasts.append(dict(dataset=r.dataset,H=r.pred_len,component=key,arm_initial=r.arm_x,arm_final=r.arm_y,mse_0=r.mse_x,mse_1=r.mse_y,mae_0=r.mae_x,mae_1=r.mae_y,MSE_pct=100*(1-r.mse_y/r.mse_x),MAE_pct=100*(1-r.mae_y/r.mae_x)))
q=pd.DataFrame(contrasts)
q.to_csv(OUT/'factorial.csv',index=False)
for k,x in q.groupby('component'):
    print(k,'over 64',[(s,int((x[s]>0).sum()),round(x[s].mean(),4),round(x[s].median(),4)) for s in ('MSE_pct','MAE_pct')])
    print(k,x.groupby('dataset').MSE_pct.median().round(4).to_dict())
print('input scale',train['T (degC)'].mean(),train['T (degC)'].std(ddof=0))
