"""Compare disjoint test targets. The 336-point history can still overlap."""
from pathlib import Path
import numpy as np, csv
ROOT=Path(__file__).resolve().parent
def audit():
    data={k:np.load(ROOT/'supp'/('Weather_'+k+'.npy'),mmap_mode='r') for k in ['true','MS_2021','DLinear_2021']}
    H=96
    sample=np.arange(0,len(data['true']),H)
    truth=data['true'][sample]
    rows={}
    for model in ['DLinear','MS']:
        err=data[model+'_2021'][sample]-truth
        rows[model]=(err**2).mean(axis=(1,2),dtype=np.float64)
    with (ROOT/'generated/weather_disjoint.csv').open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.writer(f)
        out.writerow(['origin_index','DLinear_mse','MS_mse'])
        out.writerows(zip(sample,rows['DLinear'],rows['MS']))
    print(len(sample),sample[-1],np.sum(rows['MS']<rows['DLinear']),rows['DLinear'].mean(),rows['MS'].mean(),100*(1-rows['MS'].mean()/rows['DLinear'].mean()))
    assert len(sample)==109 and len(sample)*H==10464
if __name__=='__main__':
    audit()
