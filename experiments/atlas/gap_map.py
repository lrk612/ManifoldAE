"""Compare the coverage of the observed points and training-only midpoint probes."""
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.colors import LogNorm
import numpy as np
from scipy.spatial import cKDTree
import torch

from pilot import OUT, load, prepare, neighbors
from bridges import midpoints
from verify import encode
from topology import _mesh
from report import table


@torch.no_grad()
def error(net,x,radius):
    values = []
    for b in x.split(1024):
        h = encode(net,b)
        idx = net.moe.gate(h).argmax(1)
        f = torch.stack([m(h)[0] for m in net.moe.experts],1)
        y = net.autoencoder.decode(f[torch.arange(len(b)),idx])
        values.append((y-b).norm(dim=1)/radius)
    return torch.cat(values).numpy()


def plot():
    # Grid geometry and the observation projection enter only after fitting.
    ds,data,_,_,_ = prepare('klein',1)
    x = data.double()
    n = 256
    q = _mesh('klein',n)[0]
    pr = ds.projection_matrix.T.astype(float)
    grid = torch.from_numpy(q@pr)
    radius = (grid-grid.mean(0)).square().sum(1).mean().sqrt().item()
    dist = cKDTree(x.numpy()).query(grid.numpy())[0]/radius
    raw,accepted = [load('klein',tag).eval().double() for tag in ('fine12','probe12')]
    before,after = [error(model,grid,radius) for model in (raw,accepted)]
    bad = before>.05
    # Reconstruct the same quadratic probes used by the training diagnostic.
    center = x.mean(0)
    _,s,v = torch.linalg.svd(x-center,full_matrices=False)
    axes = v[s>s.max()*1.e-6]
    points = midpoints((x-center)@axes.T,neighbors(x,120),2)
    query = (grid-center)@axes.T
    off = (grid-center-query@axes).norm(dim=1).numpy()
    probes = np.hypot(cKDTree(points.flatten(0,1).numpy()).query(query.numpy())[0],off)/radius
    row = dict(system='klein',n=n,above=int(bad.sum()),after=int((after>.05).sum()),
               max_before=before.max(),max_after=after.max())
    for label,d in [('train',dist),('midpoint',probes)]:
        row.update({label+'_all':np.median(d),label+'_bad':np.median(d[bad]),
                    label+'_at_max':d[before.argmax()]})
    print(row,flush=True)
    table(OUT/'gap_map.csv',[row])
    fig,axes = plt.subplots(1,3,figsize=(12.6,3.65),layout='constrained')
    for i,(ax,values,title) in enumerate(zip(axes,(dist,before,after),
                    ('Distance to training data','First fit','Fit accepted after probing'))):
        a = values.reshape(n,n).T
        scale = LogNorm(vmin=.001 if not i else .0001,vmax=.16 if not i else 1.)
        im = ax.imshow(a,origin='lower',aspect='auto',norm=scale,interpolation='nearest',
                       cmap='viridis' if not i else 'magma')
        if i<2:
            ax.contour(before.reshape(n,n).T,[.05],colors=['#6bffff'],linewidths=1.)
            u,v = divmod(int(before.argmax()),n)
            ax.scatter([u],[v],s=65,color='none',edgecolors='white',lw=1.2)
        if i!=1:
            fig.colorbar(im,ax=ax,fraction=.055,pad=.03)
        ax.set_title(title,fontsize=12,pad=12,weight='bold',color='#1d3b50')
        ax.set_xlabel(('Median distance' if i==0 else 'Max. Top-1 error')+
                      f'   {(np.median(values) if i==0 else values.max()):.4f}',labelpad=9)
        ax.set(xticks=[],yticks=[])
    fig.savefig(Path(__file__).parent/'results/gap_map.png',dpi=160,bbox_inches='tight')


if __name__=='__main__':
    torch.set_num_threads(1)
    plot()
