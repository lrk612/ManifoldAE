"""Locate all learned chart traces on the single physical boundary of the strip."""
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import torch
from pilot import load
from topology import _surface,ManifoldDataset


@torch.no_grad()
def evaluate(net,u,v):
    pr = ManifoldDataset('mobius',high_dim=64,seed=1).projection_matrix
    x = torch.from_numpy(_surface('mobius',u,v)@pr.T)
    scores = []
    for block in x.split(2048):
        h = net.autoencoder.encode(.99*block,block.new_full((len(block),1),.99))
        scores.append(net.moe.gate(h))
    score = torch.cat(scores).numpy()
    return score.max(1,keepdims=True)-score


def plot():
    fig,axes = plt.subplots(2,2,figsize=(11.6,6.0),gridspec_kw={'width_ratios':[1.,1.12]})
    fig.subplots_adjust(left=.105,right=.98,bottom=.16,top=.88,wspace=.16,hspace=.4)
    u = np.linspace(0,2*np.pi,720)
    v = np.linspace(-.5,.5,144)
    grid = np.meshgrid(u,v)
    theta = np.linspace(0,4*np.pi,2400,endpoint=False)
    for r,tag in enumerate(['mdft1','edft1']):
        net = load('mobius',tag).double().eval()
        k = net.moe.n_experts
        gap = evaluate(net,*[a.ravel() for a in grid]).reshape(len(v),len(u),k)
        edge = evaluate(net,theta,np.full_like(theta,.5))
        # Order by first entry into U. A row may contain two separate intervals.
        hit = edge<.5
        entry = hit&~np.roll(hit,1,axis=0)
        order = np.argsort(np.where(entry.any(0),entry.argmax(0),len(theta)))
        colors = plt.get_cmap('tab20')(np.arange(k)*7%20)
        colors[order[0]] = [.02,.37,.52,1]
        ax,bar = axes[r]
        ax.imshow(colors[gap.argmin(2)],origin='lower',extent=(0,2,-.5,.5),aspect='auto')
        ax.set_xticks([0,1,2],['0',r'$\pi$',r'$2\pi$'])
        ax.set_yticks([-.5,0,.5],['−0.5','0','0.5'])
        ax.set_ylabel(f'K = {k}',rotation=0,labelpad=29,va='center',weight='bold')
        for i,j in enumerate(order):
            for sign in (0,1):
                keep = hit[:,j] if not sign else edge[:,j]==0.
                widths = np.diff(np.r_[0,keep.astype(int),0])
                a = np.flatnonzero(widths==1)
                b = np.flatnonzero(widths==-1)
                scale = 4/len(theta)
                for start,stop in zip(a,b):
                    bar.barh(i,(stop-start)*scale,left=start*scale,height=.75 if not sign else .48,
                             color=colors[j],alpha=.32 if not sign else 1,linewidth=0)
        bar.axvline(2,ls='--',color='#9CABBA',lw=.8,zorder=0)
        bar.set_xticks([0,1,2,3,4],['0',r'$\pi$',r'$2\pi$',r'$3\pi$',r'$4\pi$'])
        bar.set(xlim=(0,4),ylim=(k-.5,-.5))
        bar.set_yticks(range(k),[str(t) for t in order],fontsize=7)
        bar.set_facecolor('#F1F5F8')
        for panel in (ax,bar):
            for sp in panel.spines.values():
                sp.set_visible(False)
            panel.tick_params(length=0,pad=5,colors='#34495E')
    axes[0,0].set_title('Top-1 routing on the unrolled strip',loc='left',pad=14)
    axes[0,1].set_title('One row per expert along the physical edge',loc='left',pad=14)
    fig.text(.105,.047,'The edge runs along the top, then the bottom. The endpoints coincide. Pale bands show the extended chart domains.',
             fontsize=10,color='#34495E')
    folder = Path(__file__).parent/'results'
    folder.mkdir(exist_ok=True)
    fig.savefig(folder/'strip.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    torch.set_num_threads(1)
    plot()
