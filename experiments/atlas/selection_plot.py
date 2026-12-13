"""Klein example with the same observation projection and frozen Phase 1 origin."""
from pathlib import Path
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, LogNorm
import numpy as np
import torch

from pilot import load
from topology import ManifoldDataset, _mesh
from figure import COLORS


@torch.no_grad()
def comparison(tag,n):
    net = load('klein','general/'+tag+'/refined').double().eval()
    if net.data_seed!=5:
        raise ValueError('Expected data seed 5')
    ds = ManifoldDataset('klein',high_dim=64,seed=5)
    x = torch.from_numpy(_mesh('klein',n)[0]@ds.projection_matrix.T)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    owners,errors = [],[]
    for v in x.split(1024):
        h = net.autoencoder.encode(.99*v,v.new_full((len(v),1),.99))
        k = net.moe.gate(h).argmax(1)
        f = torch.stack([e(h)[0] for e in net.moe.experts],1)
        y = net.autoencoder.decode(f[torch.arange(len(k)),k])
        owners.append(k)
        errors.append((y-v).norm(dim=1)/radius)
    return tuple(torch.cat(v).numpy().reshape(n,n).T for v in (owners,errors))


def plot():
    n = 256
    fig,axes = plt.subplots(2,3,figsize=(11.7,6.6))
    fig.subplots_adjust(left=.092,right=.91,top=.87,bottom=.15,hspace=.09,wspace=.075)
    tags = ['edge5','scale5','retry5_1']
    titles = ['40 neighbors','120 neighbors','120 neighbors, new fit']
    for col,tag in enumerate(tags):
        owner,err = comparison(tag,n)
        a,b = axes[:,col]
        a.set_title(titles[col],pad=12,fontsize=12)
        a.imshow(owner,cmap=ListedColormap(COLORS),vmin=-.5,vmax=7.5,
                 interpolation='nearest',origin='lower',aspect='auto')
        im=b.imshow(err,cmap='magma',norm=LogNorm(vmin=1.e-4,vmax=1.),
                    interpolation='nearest',origin='lower',aspect='auto')
        if err.max()>.05:
            b.contour(err,[.05],colors=['#65EAEA'],linewidths=1.)
        i,j = np.unravel_index(err.argmax(),err.shape)
        b.scatter(j,i,s=68,facecolors='none',edgecolors='white',lw=1.1)
        b.set_xlabel(f'Maximum  {err.max():.4f}',fontsize=10,labelpad=10)
        for ax in (a,b):
            ax.set(xticks=[],yticks=[])
            for side in ax.spines.values():
                side.set_visible(False)
    axes[0,0].set_ylabel('Top-1 chart',labelpad=16)
    axes[1,0].set_ylabel('Relative error',labelpad=16)
    fig.colorbar(im,cax=fig.add_axes([.928,.15,.012,.343]))
    fig.text(.092,.038,'Cyan outlines indicate error above 0.05. White circles mark the largest error. Expert numbers are local to each fit.',
             fontsize=9.5,color='#34495E')
    fig.savefig(Path(__file__).parent/'results'/'selection.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(1)
    plot()
