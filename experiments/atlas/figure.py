"""Visualize learned routing, local coordinates and same-point cross-chart errors."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
import numpy as np
import torch

from pilot import load
from topology import _surface, ManifoldDataset

COLORS = ['#146C94','#EB723C','#248369','#A14F80','#DBA426','#6C59B5','#57A7B6','#A54B37']


@torch.no_grad()
def grid(net, name, n):
    # Use native parameters only to construct an independent diagnostic grid.
    v,u = np.mgrid[0:n,0:n]
    points = _surface(name, (u.ravel()+.5)*2*np.pi/n,(v.ravel()+.5)*2*np.pi/n)
    projection = ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    x = torch.from_numpy(points @ projection.T)
    a = net.autoencoder
    owner, code = [],[]
    for block in x.split(1024):
        h = a.encode(.99*block,block.new_full((len(block),1),.99))
        i = net.moe.gate(h).topk(2,1).indices[:,0]
        rows = torch.arange(len(block))
        zi = torch.stack([e.encoder(h) for e in net.moe.experts],1)[rows,i]
        owner.append(i)
        code.append(zi)
    return [torch.cat(y).numpy() for y in (owner,code)]


def show():
    fig = plt.figure(figsize=(12,9.2),facecolor='white')
    spec = fig.add_gridspec(4,3,left=.12,right=.895,bottom=.09,top=.92,
                            width_ratios=[1,1.12,1],wspace=.12,hspace=.19)
    n = 320
    for r,(name,tag) in enumerate([('torus','base'),('torus','cvel'),('klein','base'),('klein','cvel')]):
        model = load(name,tag).double().eval()
        owner,z = grid(model,name,n)
        at = fig.add_subplot(spec[r,0])
        at.imshow(owner.reshape(n,n),origin='lower',cmap=ListedColormap(COLORS),
                  vmin=-.5,vmax=7.5,interpolation='nearest',aspect='auto')
        at.text(-.055,.5,name.capitalize()+'\n'+('v7' if tag=='base' else 'Graph + cycle'),
                ha='right',va='center',transform=at.transAxes,fontsize=10,color='#172B40')
        # Independent translation and isotropic scaling per expert, for display only.
        az = fig.add_subplot(spec[r,1])
        active = np.unique(owner)
        cols = min(4,len(active))
        rows = int(np.ceil(len(active)/cols))
        for j,k in enumerate(active):
            points = z[owner==k]
            origin = .5*(points.max(0)+points.min(0))
            pts = (points-origin)/np.ptp(points,axis=0).max()*.9
            az.scatter(pts[:,0]+(j%cols),pts[:,1]-(j//cols),s=.035,c=COLORS[k],
                       linewidths=0,rasterized=True)
        az.set(xlim=(-.52,cols-.48),ylim=(.48-rows,.52),aspect='equal')
        err = fig.add_subplot(spec[r,2])
        # Find equal-input seam gaps by bisection, not differences of neighboring points.
        from transition import _boundaries, _features
        pr = torch.from_numpy(ManifoldDataset(name,high_dim=64,seed=1).projection_matrix).T.double()
        from transition import _native
        with torch.no_grad():
            _,q,i,j,_,_ = _boundaries(model,name,pr,n)
            h = _features(model,_native(name,q)@pr)
            f = torch.stack([e(h)[0] for e in model.moe.experts],1)
            row = torch.arange(len(q))
            dist = (model.autoencoder.decode(f[row,i])-model.autoencoder.decode(f[row,j])).norm(dim=1)
        dots = err.scatter(q[:,0]%1,q[:,1]%1,c=dist,s=3.2,cmap='magma',linewidths=0,
                           norm=LogNorm(1.e-4,.2),rasterized=True)
        err.set(xlim=(0,1),ylim=(0,1))
        for ax in (at,az,err):
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_facecolor('#F5F7FA' if ax!=az else 'white')
            for spine in ax.spines.values():
                spine.set_visible(False)
        if not r:
            for ax,title in zip((at,az,err),('Routing in (u, v)','Local 2D coordinates','Gap at a switch')):
                ax.set_title(title,pad=16,fontsize=12,color='#172B40')
    bar = fig.colorbar(dots,cax=fig.add_axes([.91,.23,.012,.57]))
    bar.ax.tick_params(labelsize=9,length=2)
    bar.outline.set_visible(False)
    fig.text(.12,.035,'Each color identifies one expert in its row. Coordinates are centered and scaled separately. The gap scale is shared.',
             color='#45596D',fontsize=10)
    dest = Path(__file__).parent/'results'
    dest.mkdir(exist_ok=True)
    fig.savefig(dest/'charts.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(1)
    show()
