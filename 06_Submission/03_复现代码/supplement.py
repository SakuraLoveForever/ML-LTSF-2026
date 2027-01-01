"""Controlled CPU follow-up. Run next to source/ and dataset/ (see README)."""
from pathlib import Path
from types import SimpleNamespace as Namespace
import copy, csv, gc, hashlib, json, platform, random, sys, time
import os
if __name__=='__main__' and 'Autoformer' in sys.argv[3:]:
    os.environ['OPENBLAS_NUM_THREADS']='1'
    os.environ['MKL_NUM_THREADS']=sys.argv[2]
    os.environ['OMP_NUM_THREADS']=sys.argv[2]
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'source'))
from data_provider.data_loader import Dataset_ETT_hour, Dataset_Custom
from models import MS_MixLinear, DLinear, Autoformer

L, H = 336, 96
SAVE = ROOT / 'supp'
SAVE.mkdir(exist_ok=True)

class UnitResidual(nn.Module):
    """Use the same projection as the gated branch, with a fixed multiplier of one."""
    def __init__(self, channel_mix):
        super().__init__()
        self.projection = channel_mix.projection

    def forward(self, y):
        return y + self.projection(y)

def prepare(name):
    filename, cls = ('weather.csv', Dataset_Custom) if name == 'Weather' else ('ETTh2.csv', Dataset_ETT_hour)
    path = ROOT / 'dataset' / filename
    actual = hashlib.sha256(path.read_bytes()).hexdigest()
    reference = (ROOT / 'source/02_Experiments/baselines/SHA256SUMS').read_text(encoding='utf8')
    assert any(row.split()[0] == actual and row.endswith('/'+filename) for row in reference.splitlines())
    datasets = [cls(root_path=str(path.parent), data_path=filename, flag=part, size=[L, 48, H],
                    features='M', target='OT', timeenc=1, freq='t' if name=='Weather' else 'h')
                for part in ('train','val','test')]
    meta = ROOT/'source/02_Experiments/sample_order'
    with (meta/f'sample_order_{name}_sl336_pl96.csv').open(encoding='utf-8-sig') as f:
        times = [row['target_start'] for row in csv.DictReader(f)]
    start = 42157 if name=='Weather' else 11520
    frame = pd.read_csv(path)
    timestamps = pd.to_datetime(frame.date.iloc[start:start+len(times)])
    assert len(datasets[2]) == len(times) and np.array_equal(timestamps.values,pd.to_datetime(times).values)
    np.testing.assert_allclose(datasets[2].scaler.mean_,datasets[0].scaler.mean_)
    print(name, 'windows', [len(part) for part in datasets], 'hash',actual, flush=True)
    return datasets

def make_model(arm, channels):
    config = Namespace(seq_len=L, label_len=48, pred_len=H, individual=False,
                       enc_in=channels, dec_in=channels, c_out=channels,
                       use_chmix=arm!='A', use_freq_filter=arm!='NoFilter',
                       use_multiscale=True, use_revin=arm!='NoRevIN',
                       moving_avg=25, output_attention=False, freq='h', factor=1,
                       embed_type=0, embed='timeF', d_model=512, n_heads=8,
                       d_ff=2048,e_layers=2,d_layers=1,dropout=0.05,activation='gelu')
    if arm=='Autoformer':
        return Autoformer.Model(config)
    if arm=='DLinear':
        return DLinear.Model(config)
    model=MS_MixLinear.Model(config)
    if arm=='Unit':
        model.channel_mix=UnitResidual(model.channel_mix)
    return model

def forward(model, batch, auto):
    x,y,mx,my = (v.float() for v in batch)
    if auto:
        decoder=torch.cat((y[:,:48],torch.zeros_like(y[:,-H:])),dim=1)
        pred=model(x,mx,decoder,my)
    else:
        pred=model(x)
    return pred,y[:,-H:]

@torch.inference_mode()
def evaluate(model, loader, auto, store=False):
    model.eval()
    se,ae,n=0.,0.,0
    chunks=[]
    for batch in loader:
        pred,truth=forward(model,batch,auto)
        diff=pred-truth
        se+=float(diff.square().sum(dtype=torch.float64))
        ae+=float(diff.abs().sum(dtype=torch.float64))
        n+=diff.numel()
        if store:
            chunks.append(pred.numpy())
    assert n==len(loader.dataset)*H*loader.dataset.data_x.shape[1]
    return se/n,ae/n,np.concatenate(chunks) if store else None

def train(datasets, name, arm, seed):
    prefix=SAVE/f'{name}_{arm}_{seed}'
    if prefix.with_suffix('.json').exists():
        print(prefix.stem,'cached')
        return
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    auto=arm=='Autoformer'
    bs=8 if auto else (16 if name=='Weather' else 32)
    lr=1e-4 if auto or name=='Weather' else 0.05
    train_set, val_set, test_set=datasets
    if auto:
        torch.backends.mkldnn.enabled=False
    model=make_model(arm,train_set.data_x.shape[1]).float()
    shuffle=torch.Generator().manual_seed(seed)
    train_loader=DataLoader(train_set,batch_size=bs,shuffle=True,drop_last=True,
                            generator=shuffle)
    valid_loader=DataLoader(val_set,batch_size=bs)
    test_loader=DataLoader(test_set,batch_size=bs)
    optimizer=torch.optim.Adam(model.parameters(),lr=lr)
    best_loss=float('inf')
    history=[]
    t0=time.time()
    # Retain only complete epochs. The loader and dropout states continue from that epoch.
    resume=prefix.with_suffix('.resume')
    if auto and resume.exists():
        snap=torch.load(resume,map_location='cpu',weights_only=True)
        model.load_state_dict(snap['network'])
        optimizer.load_state_dict(snap['optimizer'])
        best_loss,best_epoch,best,history=snap['best_loss'],snap['best_epoch'],snap['best'],snap['history']
        shuffle.set_state(snap['shuffle'])
        torch.set_rng_state(snap['rng'])
        del snap
        print('Resume after epoch',len(history))
    for epoch in range(len(history)+1,11):
        model.train()
        total=0.
        for i,batch in enumerate(train_loader):
            optimizer.zero_grad(set_to_none=True)
            pred,y=forward(model,batch,auto)
            loss=(pred-y).square().mean()
            if not torch.isfinite(loss):
                raise ValueError(f'nonfinite loss at epoch {epoch} batch {i}')
            loss.backward()
            optimizer.step()
            total+=loss.item()
            if epoch==1 and i==4:
                print(prefix.stem,'step5',round(time.time()-t0,2),flush=True)
            if auto and (i+1) % 200 == 0:
                print('Autoformer',epoch,i+1,'steps', round(time.time()-t0,1),flush=True)
        val=evaluate(model,valid_loader,auto)[0]
        history.append(dict(epoch=epoch,train=total/len(train_loader),validation=val,lr=optimizer.param_groups[0]['lr']))
        print(prefix.stem,epoch,round(val,7),round(time.time()-t0,1),flush=True)
        if val<best_loss:
            best_loss=val
            best=copy.deepcopy(model.state_dict())
            best_epoch=epoch
        if epoch-best_epoch>=3:
            break
        for group in optimizer.param_groups:
            group['lr']=lr*0.5**(epoch-1)
        if auto:
            partial=resume.with_suffix('.tmp')
            torch.save(dict(network=model.state_dict(),optimizer=optimizer.state_dict(),
                            best_loss=best_loss,best_epoch=best_epoch,best=best,history=history,
                            shuffle=shuffle.get_state(),rng=torch.get_rng_state()),partial)
            partial.replace(resume)
    model.load_state_dict(best)
    store = name=='ETTh2' or (seed==2021 and arm in ['DLinear','MS','Unit','A'])
    mse,mae,pred=evaluate(model,test_loader,auto,store)
    result=dict(dataset=name,arm=arm,seed=seed,torch=str(torch.__version__),numpy=np.__version__,
                python=platform.python_version(),batch=bs,lr=lr,history=history,best_epoch=best_epoch,
                n_test=len(test_set),params=sum(p.numel() for p in model.parameters()),mse=mse,mae=mae)
    assert np.isfinite(mse)
    if store:
        np.save(prefix.with_suffix('.npy'),pred)
        torch.save(best,prefix.with_suffix('.pt'))
        truth=np.stack([test_set[i][1][-H:] for i in range(len(test_set))]).astype('float32')
        truth_file=SAVE/f'{name}_true.npy'
        if truth_file.exists():
            assert np.array_equal(np.load(truth_file),truth)
        else:
            np.save(truth_file,truth)
        assert np.isclose(np.mean((pred-truth)**2,dtype=np.float64),mse)
    prefix.with_suffix('.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print('RESULT',prefix.stem,mse,mae,'epoch',best_epoch,flush=True)

if __name__=='__main__':
    name=sys.argv[1]
    torch.set_num_threads(int(sys.argv[2]))
    torch.set_num_interop_threads(1)
    print('READY',name,sys.argv[3:],flush=True)
    datasets=prepare(name)
    for seed in ([2021,2022,2023] if name=='Weather' else [2021]):
        for arm in sys.argv[3:]:
            train(datasets,name,arm,seed)
            gc.collect()
    print('FINISHED',name,sys.argv[3:],flush=True)
