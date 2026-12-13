"""Locate the small second boundary contact in the seed-8 diagnostic model."""
import numpy as np
from matplotlib import pyplot as plt
import torch

from pilot import HERE, OUT, load
from domain import logits
from certify import layers
from topology import _surface
from report import rows


def plot():
    tag = 'unified8'
    result = rows(OUT/tag/'strip_edge_mobius_128_0.5.csv')
    event, = [r for r in result if r['domain']=='U' and r['components']=='2']
    k = int(event['expert'])
    roots = np.array([float(x.split('@')[1]) for x in event['angles'].split()]).reshape(-1,2)
    lo,hi = min(roots,key=lambda pair:pair[1]-pair[0])
    mid = (lo+hi)/2
    model = layers(load('mobius',tag).eval().double(),'mobius')

    def gap(u,v):
        s = logits(model,_surface('mobius',u,v))
        return np.delete(s,k,axis=1).max(1)-s[:,k]

    fig,(left,right) = plt.subplots(1,2,figsize=(10.2,3.9),layout='constrained')
    teal,red,navy = '#167a77','#be4020','#193449'
    u = np.linspace(mid-.64,mid+.64,540)
    v = np.linspace(-.5,.5,320)
    a,b = np.meshgrid(u,v)
    s = gap(a.ravel(),b.ravel()).reshape(a.shape)
    left.contourf(u,v,s,[-1e5,0,.5],colors=[teal,'#ffc894'])
    left.contour(u,v,s,[.5],colors=[red],linewidths=.9)
    left.plot([lo,hi],[.5,.5],color=red,lw=5,clip_on=False,zorder=5)
    left.annotate('Second contact',xy=(mid,.5),xytext=(mid+.13,.34),color=red,
                  arrowprops=dict(arrowstyle='->',color=red))
    left.text(mid,-.27,'Top 1',color='white',weight=600,ha='center')
    left.set(title=f'A    Expert {k} on the unfolded strip',xlabel='Angle u (rad)',ylabel='Width coordinate v',
             ylim=(-.5,.5),yticks=[-.5,-.25,0,.25,.5])
    u = np.linspace(mid-.037,mid+.037,1024)
    g = gap(u,np.full_like(u,.5))
    right.axvspan(lo,hi,color='#ffedde')
    right.axhline(.5,color=red,lw=1.5,ls='--')
    right.axhline(0,color=teal,lw=1.2,ls=':')
    right.plot(u,g,color=navy,lw=2.5)
    right.fill_between(u,g,.5,where=g<.5,color='#ffc894')
    right.text(.5,.93,f'Arc in U    {hi-lo:.4f} rad',ha='center',transform=right.transAxes,color=red)
    right.set(title='B    Upper physical edge (v = 0.5)',xlabel='Angle u (rad)',
              ylabel='Best competing logit minus expert logit',xlim=(u[0],u[-1]),ylim=(-.08,1.3*g.max()))
    right.set_xticks([lo,mid,hi],labels=[f'{s:.4f}' for s in (lo,mid,hi)])
    for ax in (left,right):
        ax.set_title(ax.get_title(),color=navy,weight='bold',pad=15)
        ax.tick_params(colors=navy)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e4e9ed')
        for side in ax.spines.values():
            side.set_color('#80919d')
    fig.savefig(HERE/'results/edge_zoom.png',dpi=180,bbox_inches='tight')


if __name__=='__main__':
    torch.set_num_threads(1)
    plot()
