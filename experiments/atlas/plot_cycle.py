"""Compare coverage, routing and fragmentation under clean-input re-encoding."""
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent/'results'


def draw():
    with (ROOT/'cycle_gate.csv').open() as f:
        records = {(int(r['K']),r['tag']):r for r in csv.DictReader(f) if r['trained']=='n8'}
    ks = [8,22,23,30,4]
    labels = [f'Lorenz    K{k}' for k in ks[:-1]]+['KS      K4']
    colors = ['#546783','#d3541c','#00786f']
    methods = [('gate','Learned gate'),('nearest','Re-encoding only'),('bounded','Re-encoding + gate')]
    fig,axes = plt.subplots(1,2,figsize=(10.6,5),sharey=True)
    fig.subplots_adjust(left=.15,right=.975,bottom=.14,top=.78,wspace=.13)
    for ax,title in zip(axes,['Failed neighborhoods (%)','Training components / K']):
        ax.spines[:].set_visible(False)
        ax.set_facecolor('#f7f9fc')
        ax.set_axisbelow(True)
        ax.set_title(title,loc='left',fontsize=12,pad=12,color='#19334d',weight='bold')
        ax.grid(axis='x',color='#dbe2ea',lw=.8)
        ax.tick_params(axis='both',length=0,pad=7,colors='#314359')
        ax.set_ylim(4.63,-.58)
        ax.set_yticks(np.arange(5),labels)
        ax.axhline(3.5,lw=1,color='#c0cddb')
    for n,(method,title) in enumerate(methods):
        rows = [records[k,method] for k in ks]
        rate = [100*int(r['actual_bad'])/int(r['n']) for r in rows]
        pieces = [int(r['components'])/int(r['K']) for r in rows]
        y = np.arange(5)+.236*(n-1)
        for ax,vals in zip(axes,[rate,pieces]):
            for j,v in enumerate(vals):
                ax.plot(v,y[j],'o',color=colors[n],ms=6.3,label=title if not j else None,clip_on=False)
                ax.annotate(f'{v:.3g}',(v,y[j]),(7,0),textcoords='offset points',
                            fontsize=9,va='center',color=colors[n])
    a,b = axes
    a.set_xscale('symlog',linthresh=.01)
    a.set_xticks([0,.01,.1,1,5],['0','0.01','0.1','1','5'])
    a.minorticks_off()
    a.set_xlim(-.001,14)
    b.set_xticks([1,2,4,6,8])
    b.set_xlim(.5,9.8)
    b.axvline(1,ls='--',color='#516b82',lw=1,zorder=0)
    fig.legend(*a.get_legend_handles_labels(),loc='upper left',bbox_to_anchor=(.125,.98),
               ncol=3,frameon=False,fontsize=11,handletextpad=.1)
    fig.savefig(ROOT/'cycle_gate.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    draw()
