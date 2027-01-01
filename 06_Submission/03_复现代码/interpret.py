"""Take supplementary evidence only from the fitted CPU models.
The plotted errors are scored on the full original channel set, prior to display rescaling.
"""
import os, sys, csv, math, json, hashlib, gc
# Prevent BLAS from reserving one large worker arena per logical processor on the analysis host.
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['MKL_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import numpy as np
import pandas as pd
from supplement import ROOT, SAVE, H,L,torch,prepare,make_model
from torch.utils.data import DataLoader
G=ROOT/'generated'
G.mkdir(exist_ok=True)
torch.set_num_threads(2)
def file(ds,arm,ext,seed=2021):
    return SAVE/f'{ds}_{arm}_{seed}.{ext}'
def weights(ds,arm):
    return torch.load(file(ds,arm,'pt'),map_location='cpu',weights_only=True)
def out(d,name):
    d.to_csv(G/(name+'.csv'),index=False,encoding='utf-8-sig')
def prediction(ds,arm,y):
    v=np.load(file(ds,arm,'npy'),mmap_mode='r')
    assert v.shape==y.shape
    with file(ds,arm,'json').open() as f: record=json.load(f)
    mse=mae=0.
    for i in range(0,len(y),256):
        delta=v[i:i+256]-y[i:i+256]
        assert np.isfinite(delta).all()
        mse+=np.sum(delta**2,dtype=np.float64)
        mae+=np.sum(abs(delta),dtype=np.float64)
    assert abs(mse/y.size-record['mse'])<1e-6 and abs(mae/y.size-record['mae'])<1e-6
    return v
def original(ds):
    frame=pd.read_csv(ROOT/'dataset'/('weather.csv' if ds=='Weather' else 'ETTh2.csv'))
    train,_,test=prepare(ds)
    y=np.load(SAVE/f'{ds}_true.npy',mmap_mode='r')
    assert len(y)==len(test)
    for i in range(0,len(y),200):
        np.testing.assert_allclose(y[i],test[i][1][-H:].astype('float32'))
    origin=42157 if ds=='Weather' else 11520
    return frame,test,y,origin
def curve(ds,frame,test,y,origin,preds,idx,c):
    j=origin+idx
    raw=frame.iloc[j-24:j+H,c+1].to_numpy()
    sigma=test.scaler.scale_[c]
    mu=test.scaler.mean_[c]
    np.testing.assert_allclose(y[idx,:,c]*sigma+mu,raw[24:],rtol=1e-5,atol=2e-5)
    chart=pd.DataFrame(dict(timestamp=frame['date'].iloc[j-24:j+H].values,
                           step=np.arange(-23,H+1),observation=raw))
    details={'index':int(idx),'channel':frame.columns[c+1],'start':str(chart.timestamp.iloc[24]),'end':str(chart.timestamp.iloc[-1])}
    for model,pred in preds.items():
        chart[model]=np.r_[np.full(24,np.nan),pred[idx,:,c]*sigma+mu]
        details[model+'_mae']=float(np.abs(chart[model].values[24:]-raw[24:]).mean())
        details[model+'_std_mae']=float(np.abs(y[idx]-pred[idx]).mean(dtype=np.float64))
    out(chart,ds+'_curve')
    print('case',ds,details)
    return details
def weather():
    ds='Weather'
    frame,test,y,origin=original(ds)
    preds={a:prediction(ds,a,y) for a in ('DLinear','MS') if file(ds,a,'npy').exists()}
    details=curve(ds,frame,test,y,origin,preds,0,1)
    panel=[]
    for arm,yhat in preds.items():
        mse=np.zeros(y.shape[2])
        mae=mse.copy()
        for i in range(0,len(y),128):
            residual=yhat[i:i+128]-y[i:i+128]
            mse+=(residual**2).sum(axis=(0,1),dtype=np.float64)
            mae+=abs(residual).sum(axis=(0,1),dtype=np.float64)
        mse/=(len(y)*H)
        mae/=(len(y)*H)
        usable=~(frame.iloc[:36887,1:]==-9999).any(axis=0).values
        details[arm+'_clean_channels_mse']=float(mse[usable].mean())
        details[arm+'_t_mae']=float(mae[1]*test.scaler.scale_[1])
        for j,field in enumerate(frame.columns[1:]):
            panel.append(dict(model=arm,index=j,field=field,MSE=mse[j],MAE=mae[j],
                              MAE_original_scale=mae[j]*test.scaler.scale_[j],include18=bool(usable[j])))
    out(pd.DataFrame(panel),'weather_channel_errors')
    model=make_model('MS',21)
    model.load_state_dict(weights(ds,'MS'))
    model.eval()
    gate=model.channel_mix.gate.detach().tanh().numpy()
    W1=model.channel_mix.projection[0].weight.detach()
    W2=model.channel_mix.projection[2].weight.detach()
    acc=torch.zeros(21,21,dtype=torch.float64)
    n=0
    # Take every 24th test origin. All 96 horizons of each selected origin are included.
    indexes=np.arange(0,len(test),24)
    seen=[]
    handle=model.channel_mix.register_forward_pre_hook(lambda module,inputs:seen.append(inputs[0].detach()))
    with torch.inference_mode():
        for start in range(0,len(indexes),16):
            sel=indexes[start:start+16]
            xx=torch.tensor(np.stack([test[i][0] for i in sel]),dtype=torch.float32)
            pred=model(xx)
            np.testing.assert_allclose(pred.numpy(),preds['MS'][sel],rtol=5e-4,atol=2e-5)
            z=seen.pop()
            a=model.channel_mix.projection[0](z).flatten(0,1)
            d=0.5*(1+torch.erf(a/math.sqrt(2)))+a*torch.exp(-a*a/2)/math.sqrt(2*math.pi)
            jac=(W2[None,:,:]*d[:,None,:])@W1
            acc+=jac.abs().sum(0,dtype=torch.float64)
            n+=len(d)
    handle.remove()
    jac=abs(gate[:,None])*acc.numpy()/n
    labels=['P','T','Tpot','Tdew','RH','VPmax','VPact','VPdef','SH','H2OC','rho','WV','WVmax','WD','rain','rain_s','SWDR','PAR','PARmax','Tlog','OT']
    out(pd.DataFrame({'field':labels,'gate':gate}),'weather_gates')
    out(pd.DataFrame({'output':labels,**dict(zip(labels,jac.T))}),'weather_jacobian')
    out(pd.DataFrame({'hidden':np.arange(1,9),**dict(zip(labels,W1.numpy().T))}),'weather_input_weights')
    out(pd.DataFrame({'output':labels,**{f'h{i+1}':v.numpy() for i,v in enumerate(W2.T)}}),'weather_output_weights')
    cross=jac.copy()
    np.fill_diagonal(cross,0)
    i,j=np.unravel_index(cross.argmax(),cross.shape)
    details.update(n_samples=len(indexes),n_rows=n,gate_min=float(gate.min()),gate_max=float(gate.max()),
                   max_pair=[labels[j],labels[i]],max_slope=float(cross[i,j]),
                   alpha=float(model.freq_filter.gate.detach().sigmoid()),
                   scales=model.decomposition.scale_logits.detach().softmax(0).tolist())
    print('weights',details)
    (G/'weather_case.json').write_text(json.dumps(details,ensure_ascii=False,indent=2),encoding='utf8')
def ett(compare=True):
    ds='ETTh2'
    frame,test,y,origin=original(ds)
    models=['DLinear','MS']+(['Autoformer'] if compare else [])
    preds={a:prediction(ds,a,y) for a in models}
    abs_err=np.abs(preds['MS']-y)
    worst=abs_err.mean(axis=(1,2),dtype=np.float64)
    idx=int(np.argmax(worst))
    c=int(np.argmax(abs_err[idx].mean(axis=0,dtype=np.float64)))
    details=curve(ds,frame,test,y,origin,preds,idx,c)
    details.update(window_count=len(worst),median=float(np.median(worst)),q95=float(np.percentile(worst,95)))
    out(pd.DataFrame({'idx':np.arange(len(worst)),**{k:np.abs(v-y).mean(axis=(1,2),dtype=np.float64) for k,v in preds.items()}}),'ETTh2_errors')
    w=weights(ds,'DLinear')
    for label in ['Seasonal','Trend']:
        mat=w['Linear_'+label+'.weight'].numpy()
        assert mat.shape==(H,L)
        pd.DataFrame(mat).to_csv(G/('ETTh2_'+label+'.csv'),index=False)
    print('worst',details)
    (G/'ett_case.json').write_text(json.dumps(details,indent=2),encoding='utf8')
def metrics():
    samples=[]
    epochs=[]
    for f in sorted(SAVE.glob('*.json')):
        x=json.loads(f.read_text(encoding='utf8'))
        curve=x.pop('history')
        assert min(curve,key=lambda y:y['validation'])['epoch']==x['best_epoch']
        epochs.extend([dict(dataset=x['dataset'],arm=x['arm'],seed=x['seed'],**row) for row in curve])
        samples.append(x)
    result=pd.DataFrame(samples)
    out(result,'cpu_metrics')
    out(pd.DataFrame(epochs),'cpu_history')
    print(result[['dataset','arm','seed','mse','mae','best_epoch']].to_string(index=False))
if __name__=='__main__':
    for key in sys.argv[1:]:
        if key=='weather': weather()
        if key in ['ett','ett_early']: ett(key=='ett')
        if key=='metrics':metrics()
        gc.collect()
