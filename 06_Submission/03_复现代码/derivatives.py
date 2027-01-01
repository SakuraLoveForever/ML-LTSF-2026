"""Independently check the local sensitivity, restored scale and time-projection matrix."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
from interpret import *
def projection():
    net=make_model('DLinear',7)
    net.load_state_dict(weights('ETTh2','DLinear'))
    net.double().eval()
    m=np.zeros((L,L))
    rows=np.arange(L)
    for j in range(-12,13):
        np.add.at(m,(rows,np.clip(rows+j,0,L-1)),1/25)
    t,s=[p.weight.detach().numpy() for p in (net.Linear_Trend,net.Linear_Seasonal)]
    combo=s+(t-s)@m
    b=net.Linear_Trend.bias.detach().numpy()+net.Linear_Seasonal.bias.detach().numpy()
    inp=torch.tensor(np.random.default_rng(27).normal(size=(2,L,7)),dtype=torch.float64,requires_grad=True)
    out=net(inp)
    other=np.einsum('hl,blc->bhc',combo,inp.detach().numpy())+b[None,:,None]
    error=abs(out.detach().numpy()-other).max()
    assert error<1e-10
    grad=torch.autograd.grad(out[0,0,0],inp)[0]
    assert abs(grad[0,-1,0].item()-combo[0,-1])<1e-10
    print('DLinear equivalent',error,'residual coefficient',s[0,-1],'effective',combo[0,-1])
    pd.DataFrame(combo).to_csv(G/'ETTh2_effective.csv',index=False)
def jacobian():
    net=make_model('MS',21)
    net.load_state_dict(weights('Weather','MS'))
    block=net.channel_mix.double()
    u=torch.linspace(-1.5,1.5,21,dtype=torch.float64)
    a=block.projection[0](u)
    d=0.5*(1+torch.erf(a/math.sqrt(2)))+a*torch.exp(-a*a/2)/math.sqrt(2*math.pi)
    J=block.gate.tanh()[:,None]*((block.projection[2].weight*d[None,:])@block.projection[0].weight)
    check=torch.autograd.functional.jacobian(lambda z:block(z)-z,u)
    err=float((J-check).detach().abs().max())
    assert err<1e-9
    print('gate Jacobian',err)
    # Absorb the fitted per-output coefficients into the final affine map.
    from copy import deepcopy
    projection=deepcopy(block.projection)
    with torch.no_grad():
        coefficient=block.gate.tanh()
        projection[2].weight.mul_(coefficient[:,None])
        projection[2].bias.mul_(coefficient)
        probe=torch.tensor(np.random.default_rng(27).normal(size=(67,96,21)),dtype=torch.float64)
        delta=(block(probe)-(probe+projection(probe))).abs().max().item()
        assert delta<1e-10
        print('absorbed gate max |difference|',delta)
    initial=make_model('MS',21)
    assert (initial.channel_mix.gate==0).all()
    assert initial.freq_filter.gate.item()==-2
    assert initial.freq_filter.cutoff_freq==84
    print('params',sum(p.numel() for p in net.parameters()))
    assert sum(p.numel() for p in net.parameters())==65220
    assert sum(p.numel() for p in make_model('Unit',21).parameters())==65199
    assert sum(p.numel() for p in make_model('A',21).parameters())==64834
if __name__=='__main__':
    projection()
    jacobian()
