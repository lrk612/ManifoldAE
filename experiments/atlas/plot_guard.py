"""Resolve the reconstructed secant into aligned and orthogonal components."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from report import rows

ROOT = Path(__file__).resolve().parent/'results'


def draw():
    cases = rows(ROOT/'worst_cross.csv')
    runs = rows(ROOT/'ks_repeats.csv')
    navy,green,red = '#213b55','#007869','#c65326'
    fig,(ax,b) = plt.subplots(1,2,figsize=(11.2,5),gridspec_kw={'width_ratios':[1.15,1.]})
    fig.subplots_adjust(left=.076,right=.97,bottom=.17,top=.83,wspace=.31)
    for panel,title in zip((ax,b),['Worst cross-split pair after projection','KS across five fine-tuning seeds']):
        panel.set_title(title,loc='left',fontweight='bold',color=navy,pad=18,fontsize=12)
        panel.set_axisbelow(True)
        panel.grid(color='#e1e9ef',lw=.7)
        panel.tick_params(length=0,pad=6,colors=navy)
        panel.spines[:].set_visible(False)
    t = np.linspace(0,np.pi,300)
    ax.fill_between(1+np.cos(t),0,np.sin(t),color='#e0f4ef')
    ax.plot(1+np.cos(t),np.sin(t),lw=1.35,ls='--',c=green)
    ax.plot([1],[0],marker='x',c=green,clip_on=False)
    ax.text(1.29,.40,'Residual ratio < 1',color=green,ha='center',fontsize=10,
            bbox=dict(facecolor='#e0f4ef',edgecolor='none',pad=2))
    for r in cases:
        c,g = float(r['cosine']),float(r['gain'])
        x,y = c*g,g*np.sqrt(max(0.,1.-c*c))
        label = 'KS' if r['name']=='ks' else 'K'+r['K']
        ax.plot([1,x],[0,y],lw=1,c='#8096a5',zorder=2)
        ax.plot(x,y,'o',ms=7,color=red,zorder=3)
        shift = (2,17) if label=='KS' else (8,-5) if label=='K8' else (8,0)
        ax.annotate(label,(x,y),shift,textcoords='offset points',color=navy,va='center')
    ax.set(xlim=(-.08,2.08),ylim=(0,1.82),xlabel='Parallel component',ylabel='Perpendicular magnitude')
    ax.set_aspect('equal',adjustable='box')
    ax.set_yticks([0,.5,1.,1.5])
    ax.xaxis.label.set_color(navy)
    ax.yaxis.label.set_color(navy)
    b.axhline(0,color=navy,ls='--',lw=1)
    for key,offset,color,label in [('bridge',-.14,red,'Bridge'),('normal',0,navy,'Normal'),
                                   ('combined',.14,green,'Combined')]:
        values = []
        for seed in range(1,6):
            row, = [r for r in runs if int(r['seed'])==seed and r['tag']==key]
            values.append(100*(max(float(row[k+'_rho']) for k in ('train','test','cross'))-1))
        x = np.arange(1,6)+offset
        b.vlines(x,0,values,lw=1.8,color=color,alpha=.55)
        b.scatter(x,values,s=39,c=color,edgecolor='white',lw=.6,zorder=4,label=label)
    b.set_xlim(.52,5.48)
    b.set_xticks(range(1,6))
    b.set_yscale('symlog',linthresh=.1)
    b.set_ylim(-.22,75.)
    b.set_yticks([-.1,0,.1,1,10],['−0.1','0','0.1','1','10'])
    b.set_ylabel('Maximum residual ratio relative to 1 (%)',color=navy)
    b.set_xlabel('Fine-tuning seed',color=navy)
    b.legend(loc='upper center',ncol=3,fontsize=9,frameon=False,handletextpad=.12,columnspacing=1.)
    fig.savefig(ROOT/'guard.png',dpi=145)
    plt.close(fig)


if __name__=='__main__':
    draw()
