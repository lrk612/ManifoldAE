"""Separate actual gate crossings from endpoint stress tests at one common initial seed."""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import NullLocator

from report import HERE,rows


TAGS = ('base','preserve','field','frame','matched','paired','adaptive','second','damped')
PARTS = [('inside','Shared endpoint','#326697','s'),('beyond','Other endpoint','#c25931','^'),
         ('tie','Gate tie','#108373','o')]
COMPONENTS = [('plane','Plane','#108373','o'),('inverse','Inverse','#514182','s'),
              ('leakage','Normal leakage','#bc7425','D')]


def plot(folder:Path):
    rows_by_id = {(r['case'],r['tag'],r['part']):r for r in rows(folder/'transition_gain.csv')
                  if r['split']=='20270321' and int(r['n'])}
    ink,muted = '#172f42','#4e657b'
    fig,(left,right) = plt.subplots(1,2,figsize=(11.6,8.1),gridspec_kw={'width_ratios':[1.,1.]})
    fig.subplots_adjust(left=.172,right=.967,bottom=.105,top=.84,wspace=.33)
    for ax,legend,title in [(left,PARTS,'Maximum relative derivative error'),
                            (right,COMPONENTS,'Components at the worst endpoint')]:
        ax.set_ylim(18.65,-.72)
        ax.set_yticks([])
        ax.set_xscale('log')
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='x',length=0,pad=7,labelcolor=muted,labelsize=9)
        ax.xaxis.set_minor_locator(NullLocator())
        ax.axhline(9,color='#becad4',lw=.8)
        ax.axvline(1,color='#93a4b4',lw=.95,ls='--',zorder=1)
        ax.grid(axis='x',color='#e5ecf0',lw=.65)
        ax.set_axisbelow(True)
        ax.text(0,1.125,title,transform=ax.transAxes,color=ink,weight='bold',size=12)
        handles = [Line2D([],[],marker=marker,ls='',color=color,label=label,ms=6)
                   for _,label,color,marker in legend]
        ax.legend(handles=handles,ncol=3,loc='lower left',bbox_to_anchor=(-.016,1.035),
                  handlelength=1,handletextpad=.35,frameon=False,borderaxespad=0,
                  columnspacing=1.18,fontsize=9)
    left.set_xlim(.11,28)
    right.set_xlim(.05,32)
    for ax,ticks in [(left,[.2,.5,1,2,5,10,20]),(right,[.1,.3,1,3,10,30])]:
        ax.set_xticks(ticks,[f'{n:g}' for n in ticks])
    tx = left.get_yaxis_transform()
    left.text(1.065,-.95,'Peak',ha='center',weight='bold',color=muted,fontsize=9,transform=tx)
    left.text(1.205,-.95,'Pair',ha='center',weight='bold',color=muted,fontsize=9,transform=tx)
    for case,start,label in [('l8',0,'K = 8'),('l23',10,'K = 23')]:
        left.text(-.447,start+4,label,weight='bold',color=ink,va='center',fontsize=10,transform=tx)
        for n,tag in enumerate(TAGS):
            y = start+n
            left.text(-.04,y,tag,ha='right',va='center',color=ink,fontsize=10,transform=tx)
            lookup = {key:rows_by_id[case,tag,key] for key,_,_,_ in PARTS}
            end = max((lookup[key] for key in ('inside','beyond')),key=lambda u:float(u['full_peak']))
            marks = (f"{float(end['full_peak']):.2f}",f"{end['peak_src']}→{end['peak_dst']}")
            for x,label0 in zip((1.065,1.205),marks):
                left.text(x,y,label0,ha='center',va='center',color=ink,transform=tx,fontsize=9.3)
            for ax,labels in ((left,PARTS),(right,COMPONENTS)):
                if n%2==0:
                    ax.axhspan(y-.49,y+.49,color='#f3f7f9',zorder=-1,ec='none')
                for j,(key,_,color,marker) in enumerate(labels):
                    value = float(lookup[key]['full_peak'] if ax is left else end[key+'_peak'])
                    if not ax.get_xlim()[0]<value<ax.get_xlim()[1]:
                        raise ValueError(f'Check scale for {case}, {tag}, {key}, {value}.')
                    ax.scatter(value,y+.22*(j-1),marker=marker,color=color,s=31,zorder=3,
                               edgecolors='white',linewidths=.55)
    fig.text(.02,.022,'Lorenz   /   initial seed 20270321     •     Peak and pair refer to endpoints only. '
             'Inverse and leakage can cancel.',color=muted,size=9)
    fig.savefig(folder/'transition_gain.png',dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
