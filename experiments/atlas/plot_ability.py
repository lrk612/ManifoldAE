"""Separate changing the partition from improving the same switches."""
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from report import rows

RESULTS = Path(__file__).resolve().parent/'results'
BLUE,TEAL,RED,GOLD,INK = '#325999','#168479','#b04740','#d08a2b','#23384a'


def plot(dest=RESULTS):
    flow = rows(dest/'ability_flow.csv')
    pairs = rows(dest/'ability_pairs.csv')
    bridge = rows(dest/'ability_bridge.csv')
    samples = rows(dest/'ability_bridge_w1.csv')
    fig,axs = plt.subplots(2,2,figsize=(12.2,7.7),layout='constrained')
    fig.get_layout_engine().set(w_pad=.23,h_pad=.17,wspace=.06,hspace=.06)
    selected = [('original','start'),('abilityFit','point'),('abilityFit','set'),('abilityFit','local')]
    gates = ['Original','Restricted','Set','Local']
    methods = ['start','owner','dual','flex_owner','flex_dual']
    names = ['Set gate','Own','Both','Own + enc.','Both + enc.']
    def panel(ax,labels,title,xlabel):
        ax.set_yticks(range(len(labels)),labels)
        ax.set_ylim(len(labels)-.45,-.55)
        ax.set_title(title,loc='left',fontsize=13,pad=12,fontweight='bold',color=INK)
        ax.set_xlabel(xlabel,color=INK)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e0e6ea',linewidth=.9)
        ax.tick_params(colors=INK,length=0,pad=6)
        for side in ax.spines.values():
            side.set_visible(False)

    def grouped(ax,series,labels,colors,fmt):
        for j,(values,label,color) in enumerate(zip(series,labels,colors)):
            b = ax.barh(np.arange(len(values))+.34*(j-.5),values,.31,label=label,color=color)
            ax.bar_label(b,fmt=fmt,padding=4,fontsize=9,color=INK)
        ax.set_xlim(0,1.21*max(map(max,series)))
        ax.legend(loc='lower left',bbox_to_anchor=(-.025,-.45),frameon=False,ncol=2,fontsize=10)

    def subset(data,c):
        return [r for r in data if (r['root'],r['arm'])==c]

    def total(data,k):
        return sum(int(r[k]) for r in data)
    groups = [subset(flow,c) for c in selected]
    a,b,c,d = axs.flat
    panel(a,gates,'A    Gate update','Failures (%)')
    grouped(a,[[100*total(g,'new_failed')/total(g,'frames') for g in groups],
               [100*(1-total(g,'both_ok')/total(g,'switches')) for g in groups]],
            ['Frame owner','Two-sided switch'],[BLUE,RED],'%.2f')
    panel(b,gates,'B    Available experts at failed switches','Failed switches (count)')
    left = np.zeros(4)
    for field,color,label in [('none',RED,'None'),('one',GOLD,'One'),('multiple',TEAL,'Two or more')]:
        data = [total([r for r in subset(pairs,g) if r['site']=='endpoints'],field) for g in selected]
        bar = b.barh(np.arange(4),data,height=.6,left=left,color=color,label=label)
        b.bar_label(bar,label_type='center',color='white',fontweight='bold',fontsize=10)
        left += data
    b.legend(loc='lower left',bbox_to_anchor=(-.025,-.45),frameon=False,ncol=3,fontsize=10)
    fixed = [[r for r in bridge if r['arm']==m] for m in methods]
    n = total(fixed[0],'switches')
    panel(c,names,f'C    Same {n:,} switches after training','Failures (count)')
    grouped(c,[[total(g,k) for g in fixed] for k in ('fail','tie_fail')],
            ['Endpoint test','Visible ties'],[RED,GOLD],'%d')
    panel(d,names,'D    Paired unconditional generation','Mean Wasserstein distance')
    def w1(m,mode):
        arm,key = ('owner','gate_w1') if m=='start' else (m,'w1')
        return mean(float(r[key]) for r in samples if r['mode']==mode and r['arm']==arm)
    grouped(d,[[w1(m,mode) for m in methods] for mode in ('soft','hard')],
            ['Soft','Hard'],[TEAL,BLUE],'%.4f')
    fig.savefig(dest/'ability_switches.png',dpi=175,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    plot()
