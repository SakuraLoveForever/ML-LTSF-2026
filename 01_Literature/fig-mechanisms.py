"""Teaching figures and algebra checks; no trained model or benchmark results."""
from pathlib import Path
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent
plt.rcParams.update({'font.size': 12, 'mathtext.fontset': 'cm',
                     'figure.facecolor': '#faf9f5', 'axes.facecolor': '#faf9f5'})
BLUE, ORANGE, GREEN = '#2864a1', '#b96927', '#35806a'

# Fixed decomposition is a reparameterized affine map.
x = np.array([1., 2., 3., 4.])
M = np.column_stack([np.convolve(np.pad(np.eye(4)[:, i], 1, mode='edge'),
                                np.ones(3) / 3, mode='valid') for i in range(4)])
t, s = M @ x, x - M @ x
rng = np.random.default_rng(2026)
Wt, Ws = rng.normal(size=(2, 4)), rng.normal(size=(2, 4))
assert np.allclose(Wt @ t + Ws @ s, (Wt @ M + Ws @ (np.eye(4) - M)) @ x)
fig, axes = plt.subplots(1, 3, figsize=(10, 2.8), constrained_layout=True)
for ax, values, symbol, color in zip(axes, [x, t, s], ['$x$', '$Mx$', '$(I-M)x$'], [BLUE,GREEN,ORANGE]):
    ax.plot(np.arange(1,5), values, 'o-', color=color)
    ax.set_xlabel('Time index'); ax.set_ylabel(symbol)
    ax.set_xticks([1,2,3,4]); ax.spines[['top','right']].set_visible(False)
fig.savefig(ROOT/'fig-decomposition.png', dpi=180); plt.close(fig)

# Two shifted windows map to the same normalized shape.
a = np.array([10.,12.,14.,16.]); b = a + 100
za, zb = (a-a.mean())/a.std(), (b-b.mean())/b.std()
assert np.allclose(za,zb)
fig, axes = plt.subplots(1,2,figsize=(9,3),constrained_layout=True)
axes[0].plot(range(1,5),a,'o-',color=BLUE); axes[0].plot(range(1,5),b,'o-',color=ORANGE)
axes[0].text(2.2,22,'10, 12, 14, 16',color=BLUE)
axes[0].text(1.1,100,'110, 112, 114, 116',color=ORANGE)
axes[1].plot(range(1,5),za,'o-',color=GREEN)
axes[1].text(1.05,.65,'Both normalized windows',color=GREEN)
for ax in axes:
    ax.set_xlabel('Time index'); ax.set_xticks([1,2,3,4]); ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Observed value'); axes[1].set_ylabel('Normalized value')
fig.savefig(ROOT/'fig-revin.png',dpi=180);plt.close(fig)

# Timestamp-conditioned expert mixing. These numbers are not learned weights.
e1,e2=np.array([10.,12.]),np.array([20.,16.])
p1,p2=.8*e1+.2*e2,.1*e1+.9*e2
assert np.allclose(p1,[12,12.8]) and np.allclose(p2,[19,15.6])
fig,axes=plt.subplots(1,2,figsize=(9,3),constrained_layout=True)
for ax,weights,pred in zip(axes,[[.8,.2],[.1,.9]],[p1,p2]):
    ax.plot([1,2],e1,'o--',color=BLUE);ax.plot([1,2],e2,'o--',color=GREEN)
    ax.plot([1,2],pred,'o-',color=ORANGE,linewidth=2)
    ax.text(1.03,20.5,fr'$\alpha=({weights[0]}, {weights[1]})$',color=ORANGE)
    ax.text(2.04,12,'Expert 1',color=BLUE);ax.text(2.04,16,'Expert 2',color=GREEN)
    ax.set_xlim(.9,2.6);ax.set_ylim(9,22);ax.set_xticks([1,2]);ax.set_xlabel('Forecast step')
    ax.spines[['top','right']].set_visible(False)
axes[0].set_ylabel('Prediction')
fig.savefig(ROOT/'fig-mole.png',dpi=180);plt.close(fig)

# Correct periodic indices, affine recurrence and exact linear trend prediction.
L=p=2; H=4
indices=np.array([L-p+1+(j-1)%p for j in range(1,H+1)])
assert indices.tolist()==[1,2,1,2]
q=np.array([(L+j-i)//p for j,i in zip(range(1,H+1),indices)])
out=2.**q*np.array([1.,3.])[indices-1]
assert np.allclose(out,[2,6,4,12])
trend=np.array([(j+1)*16-j*14 for j in [1,2]])
assert np.allclose(trend,[18,20])
results={'status':'passed','checks':['DLinear affine equivalence','RevIN shift example',
         'MoLE convex mixing','periodic one-based indexing','affine periodic recurrence','linear trend extrapolation'],
         'scope':'NumPy teaching examples only; no model training', 'mole_main_fraction':103/132,
         'mole_multiseed_fraction':56/84}
(ROOT/'algebra-checks.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
print(json.dumps(results))
