"""Internal chart collisions and transition failures are different diagnostics."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np

from report import HERE,rows


def plot(dest):
    data = rows(dest/'braid_readout.csv')
    cases = [('ks','KS  ·  bursts'),('l8','Lorenz  ·  K = 8'),('l23','Lorenz  ·  K = 23')]
    methods = ('band','refine','side','joint','decoder','trust','inverse')
    ink,blue,sky,orange = '#172940','#275a8f','#8cc8d9','#b24920'
    fig,axes = plt.subplots(2,3,figsize=(12,7.45))
    fig.subplots_adjust(top=.82,bottom=.12,left=.105,right=.982,hspace=.4,wspace=.17)
    fig.text(.03,.94,'Chart crossings and transition failures',fontsize=18,color=ink,weight='bold')
    keys = [Patch(color=blue,label='Both points select this chart'),
            Patch(color=sky,label='At least one point selects another chart')]
    fig.legend(handles=keys,ncol=2,loc='upper left',bbox_to_anchor=(.023,.921),frameon=False,
               labelcolor=ink,fontsize=10,handlelength=1.4)
    y = np.arange(len(methods))
    for col,(case,title) in enumerate(cases):
        group = [r for r in data if r['case']==case and (case!='ks' or r['split']=='bursts')]

        def total(field):
            return np.array([sum(int(r[field]) for r in group if r['tag']==tag) for tag in methods])

        a,b = axes[:,col]
        for ax in (a,b):
            ax.set_yticks(y,methods if col==0 else ['']*len(y))
            ax.set_ylim(len(methods)-.45,-.58)
            ax.set_axisbelow(True)
            ax.grid(axis='x',color='#e3e9ef',lw=.8)
            ax.tick_params(length=0,colors=ink,pad=5,labelsize=10)
            ax.axhline(1.5,ls=':',color='#a1afbc')
            for spine in ax.spines.values():
                spine.set_visible(False)
        a.set_title(title,fontsize=13,loc='left',color=ink,weight='bold',pad=12)
        counts,own = total('roots'),total('owned_roots')
        a.barh(y,own,color=blue,height=.6)
        a.barh(y,counts-own,left=own,color=sky,height=.6)
        for j,n in enumerate(counts):
            a.text(n+6,j,str(n),va='center',color=ink,fontsize=10)
        a.set_xticks([0,100,200,300])
        a.set_xlim(0,365)
        a.set_xlabel('Crossings found',color=ink)
        trials = 2*total('valid')
        if not (trials==trials[0]).all() or trials[0]<=0:
            raise ValueError('Different switch counts.')
        rates = 100*total('failed')/trials
        b.axvline(rates[1],color='#8d98a5',lw=1.5,ls='--')
        b.hlines(y,0,rates,color='#f0c5a8',lw=3)
        b.scatter(rates,y,c=orange,s=38,zorder=4)
        for j,x in enumerate(rates):
            b.text(x+.24,j,f'{x:.2f}%',va='center',color=ink,fontsize=10)
        b.set_xlim(0,10.65)
        b.set_xticks([0,2,4,6,8,10])
        b.set_xlabel(f'Failure rate over {trials[0]:,} directions',color=ink)
    fig.text(.03,.023,'Vertical dashes mark refine (same update budget without the geometry loss).  '
             'Lorenz counts pool 8 batches of 10 trajectories per K.',fontsize=10,color='#425772')
    fig.savefig(dest/'braid_transfer.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    plot(p.parse_args().dest)
