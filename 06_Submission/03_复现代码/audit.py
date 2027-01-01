"""Recompute the contrasts from archived runs. No access to training outputs needed."""
from pathlib import Path
import csv, json, math
from collections import Counter
from statistics import mean, stdev, median
import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT=Path(__file__).resolve().parent
BASE=ROOT/'source'/'02_Experiments'
OUT=ROOT/'generated'
OUT.mkdir(exist_ok=True)
DSETS=('ETTh1','ETTh2','ETTm1','Weather')
HORIZONS=(96,192,336,720)
ARMS=('Autoformer','Linear','NLinear','DLinear','RLinear','MS_MixLinear')
GROUPS=('DLinear','DLinear_A','DLinear_B','MS_MixLinear')
def sheet_data(book,name):
    rows=book[name].values
    fields=next(rows)
    return [dict(zip(fields,x)) for x in rows]

def gain(before,after):
    return 100*(1-after/before)
def save(rows,file):
    with (OUT/file).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader()
        w.writerows(rows)

def compare(raw):
    counted=Counter(r['phase'] for r in raw)
    print(counted)
    assert counted==dict(main=96,ablation=64,seeds=128,freqloss=16,sensitivity=128,switches=160)
    assert len(set(r['run_id'] for r in raw))==592
    assert sum(bool(r['reused_from']) for r in raw)==128
    assert all(r['status']=='completed' for r in raw)
    main={}; seeds={}; sw={}; sens={}; loss={}
    for r in raw:
        for k in ['seq_len','pred_len','seed','bs','params']:
            r[k]=int(r[k])
        for k in ['mae','mse','lr']:
            r[k]=float(r[k])
            assert math.isfinite(r[k])
        ds,h,m=r['dataset'],r['pred_len'],r['arm']
        if r['phase']=='main':
            main[ds,h,m]=r
        elif r['phase'] in ('ablation','seeds'):
            seeds[ds,h,m,r['seed']]=r
        elif r['phase']=='switches':
            sw[ds,h,m.removeprefix('MS_sw_')]=r
        elif r['phase']=='freqloss':
            loss[ds,h]=r
        elif r['phase']=='sensitivity':
            sens[ds,h,m,r['seq_len']]=r
    book=load_workbook(BASE/'all_results.xlsx',read_only=True,data_only=True)
    assert len(main)==96 and len(sw)==160 and len(seeds)==192 and len(sens)==128
    pairs=[]; summary=[]; ablations=[]; comparison=[]
    for ds in DSETS:
        for h in HORIZONS:
            d=main[ds,h,'DLinear']
            ms=main[ds,h,'MS_MixLinear']
            assert all(main[ds,h,m]['seed']==2021 and main[ds,h,m]['seq_len']==336 for m in ARMS)
            row=dict(dataset=ds,H=h)
            for m in ARMS:
                for key in ('mse','mae'):
                    row[m+'_'+key]=main[ds,h,m][key]
                if m in GROUPS:
                    assert row[m+'_mse']==seeds[ds,h,m,2021]['mse']
            row['MSE_reduction_pct']=gain(d['mse'],ms['mse'])
            row['MAE_reduction_pct']=gain(d['mae'],ms['mae'])
            row['best_MSE']=min(ARMS,key=lambda m:main[ds,h,m]['mse'])
            row['freq_loss_MSE']=loss[ds,h]['mse']
            row['freq_loss_MAE']=loss[ds,h]['mae']
            summary.append(row)
            group=dict(dataset=ds,H=h)
            for m in GROUPS:
                vals=[seeds[ds,h,m,seed]['mse'] for seed in (2021,2022,2023)]
                group[m]=mean(vals)
                group[m+'_sd']=stdev(vals)
            comparison.append(group)
            for label,a,b in [('RevIN','000','100'),('Multiscale','100','110'),('Filter','110','111'),('Mix','111','111_b1'),('B_only','000','000_b1')]:
                before=sw[ds,h,a]
                after=sw[ds,h,b]
                for attr in ['lr','bs','freq_loss','seq_len','pred_len','seed','dataset']:
                    assert before[attr]==after[attr]
                assert before['seed']==2021
                assert sum(before[k]!=after[k] for k in ('revin','ms','ff','chmix'))==1
                pairs.append(dict(dataset=ds,H=h,change=label,before=a,after=b,
                    MSE_0=before['mse'],MSE_1=after['mse'],MSE_reduction_pct=gain(before['mse'],after['mse']),
                    MAE_0=before['mae'],MAE_1=after['mae'],MAE_reduction_pct=gain(before['mae'],after['mae'])))
            for k in ('000','100','110','111','111_b1'):
                r=sw[ds,h,k]
                ablations.append(dict(dataset=ds,H=h,switch=k,run_id=r['run_id'],MSE=r['mse'],MAE=r['mae']))
    print('MSE, MAE wins',sum(r['MSE_reduction_pct']>0 for r in summary),sum(r['MAE_reduction_pct']>0 for r in summary),Counter(r['best_MSE'] for r in summary))
    for label in ('RevIN','Multiscale','Filter','Mix','B_only'):
        these=[r for r in pairs if r['change']==label]
        print(label,end=' ')
        for metric in ('MSE','MAE'):
            vals=[r[metric+'_reduction_pct'] for r in these]
            print(metric,sum(x>0 for x in vals),round(mean(vals),4),round(median(vals),4),end='   ')
        print()
    for m in GROUPS[1:]:
        print(m,'3-seed wins',sum(x[m]<x['DLinear'] for x in comparison))
    print('3 seeds Weather',[[round(row[k],6) for k in row if k!='dataset'] for row in comparison[-4:]])
    print('Loss gains',sum(x['freq_loss_MSE']<x['MS_MixLinear_mse'] for x in summary),sum(x['freq_loss_MAE']<x['MS_MixLinear_mae'] for x in summary))
    print('ETTh2',[(x['H'],round(x['MSE_reduction_pct'],3)) for x in summary if x['dataset']=='ETTh2'])
    print('sensitivity',[(l,sens['Weather',96,'MS_MixLinear',l]['mse']) for l in (96,192,336,512)])
    for r in sheet_data(book,'main'):
        x=main[r['dataset'],int(r['pred_len']),r['model']]
        for f in ('mse','mae'):
            assert abs(x[f]-float(r[f]))<5.1e-6
    for r in sheet_data(book,'multi_seed'):
        v=[seeds[r['dataset'],int(r['pred_len']),r['arm'],k]['mse'] for k in (2021,2022,2023)]
        assert abs(float(r['mse_mean'])-mean(v))<5.1e-6
        assert abs(float(r['mse_std_ddof1'])-stdev(v))<5.1e-6
    eff=sheet_data(book,'efficiency')
    assert len(eff)==96
    es=[{k:r[k] for k in ('model','dataset','pred_len','params','s_per_epoch_last','peak_vram_mb')} for r in eff]
    print('Weather96 cost',[(x['model'],x['params'],x['s_per_epoch_last'],x['peak_vram_mb']) for x in es if x['dataset']=='Weather' and int(x['pred_len'])==96])
    save(es,'efficiency.csv')
    save(summary,'comparison.csv')
    save(comparison,'three_seeds.csv')
    save(pairs,'module_pairs.csv')
    save(ablations,'stepwise.csv')
    save([dict(dataset=d,H=h,model=m,L=l,MSE=x['mse'],MAE=x['mae']) for (d,h,m,l),x in sens.items()],'lookback.csv')
    book.close()

if __name__=='__main__':
    with (BASE/'all_results.csv').open(encoding='utf-8-sig') as f: compare(list(csv.DictReader(f)))
