"""Plot equal-budget targets, separating fragmented domains from failed neighborhoods."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from report import rows

ROOT = Path(__file__).resolve().parent/'results'


def draw():
    data = {(int(r['K']),r['tag']):r for r in rows(ROOT/'connected.csv')}
    ks = [8,22,23,30,4]
    labels = [f'Lorenz    K{k}' for k in ks[:-1]]+['KS      K4']
    methods = [('free','Free','#506785'),('grow','Connected target','#007e71'),
               ('grow_bounded','Connected target + re-encoding','#c65017')]
    fig,axes = plt.subplots(1,2,figsize=(10.6,5.45),sharey=True)
    fig.subplots_adjust(left=.145,right=.974,bottom=.12,top=.79,wspace=.13)
    for ax,field,title in zip(axes,['off_main','actual_bad'],
                              ['Training points outside largest component','Failed test neighborhoods']):
        ax.spines[:].set_visible(False)
        ax.set_facecolor('#f6f8fa')
        ax.set_axisbelow(True)
        ax.set_title(title,loc='left',fontsize=11.3,pad=12,color='#19334d',weight='bold')
        ax.grid(axis='x',color='#dae1ec',lw=.8)
        ax.tick_params(axis='both',length=0,pad=7,colors='#314359')
        ax.set_ylim(4.63,-.59)
        ax.set_yticks(np.arange(5),labels)
        ax.axhline(3.5,lw=1,color='#bfcfdd')
        ax.set_xscale('symlog',linthresh=1)
        ax.set_xticks([0,1,3,10,30,100,300],['0','1','3','10','30','100','300'])
        ax.minorticks_off()
        ax.set_xlim(-.13,570)
        for i,(tag,label,color) in enumerate(methods):
            for j,k in enumerate(ks):
                v = int(data[k,tag][field])
                y = j+.245*(i-1)
                ax.plot(v,y,'o',color=color,ms=6,label=label if j==0 else None)
                ax.annotate(str(v),(v,y),(7,0),textcoords='offset points',va='center',
                            color=color,fontsize=9)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',bbox_to_anchor=(.52,.98),
               ncol=3,frameon=False,fontsize=11,handletextpad=.18)
    fig.savefig(ROOT/'connected.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    draw()
