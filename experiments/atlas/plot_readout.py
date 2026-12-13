"""Link frame support, routing, and chart consistency without discarding rare starts."""
from collections import defaultdict
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from report import HERE,rows


def draw():
    root = HERE/'results'
    fig,axes = plt.subplots(1,3,figsize=(12.2,4.6),gridspec_kw={'width_ratios':[1.12,1.,1.]})
    fig.subplots_adjust(wspace=.32,top=.75,bottom=.22,left=.065,right=.98)
    a,b,c = axes
    data = rows(root/'readout_scores.csv')
    traces = rows(root/'readout_tracks.csv')
    cases = ['l8','l23','ks','ks_d']
    names = ['Lorenz  K8','Lorenz  K23','KS','KS  corrected']
    tags = ['base','bounded','metric','guarded']
    labels = ['Original gate','Feature distance','Learned metric','Screened metric']
    colors = ['#445570','#9570AD','#C14A21','#007D73']
    marks = ['o','^','s','D']
    # Track counts include both ends of each violating test pair.
    for row in traces:
        if row['case']!='l8':
            continue
        x,y = float(row['train32000_max']),int(row['test_incidence'])
        outlier = row['seed']=='20261220' and row['track']=='2'
        a.scatter(x,y,color=colors[2] if outlier else colors[0],s=47 if outlier else 24,alpha=.9)
        if outlier:
            a.annotate('Batch 2, track 3',xy=(x,y),xytext=(-15,-2),textcoords='offset points',
                       ha='right',va='center',fontsize=9,color=colors[2])
    a.set_yscale('symlog',linthresh=1)
    a.set_xlim(0,.24)
    a.set_ylim(-.15,10000)
    a.set_xlabel('Farthest point from training cloud / R',fontsize=9)
    a.set_ylabel('Violating test pair endpoints',fontsize=9)
    a.set_title('Lorenz K8   /   20 tracks',loc='left',fontsize=11,fontweight='semibold',pad=12)
    a.grid(axis='y',lw=.6,color='#D9E1E5')
    grouped = defaultdict(list)
    for r in data:
        if r['case'] in cases and r['tag'] in tags and (r['case'].startswith('l') or r['split']=='bursts'):
            grouped[r['case'],r['tag']].append(r)
    for i,case in enumerate(cases):
        for j,tag in enumerate(tags):
            values = grouped[case,tag]
            failed = sum(int(r['fail']) for r in values)
            y = 3-i+.17*(1.5-j)
            for ax,x in ((b,failed),(c,mean(float(r['hard']) for r in values))):
                ax.scatter(x,y,color=colors[j],marker=marks[j],s=30,zorder=3)
                if ax is b:
                    ax.text(x+2.6,y,str(failed),va='center',fontsize=7.7,color=colors[j])
    for ax in (b,c):
        ax.set_ylim(-.48,3.48)
        ax.set_yticks([3,2,1,0],names if ax is b else ['']*4,fontsize=9)
        ax.tick_params(left=False)
        ax.grid(axis='x',lw=.55,color='#DCE4E8')
        for y in (.5,1.5,2.5):
            ax.axhline(y,color='#DCE4E8',lw=.55)
    b.set_xlim(-5,90)
    c.set_xlim(.005,.015)
    b.set_title('Failed switches',loc='left',fontsize=11,fontweight='semibold',pad=12)
    c.set_title('Hard NRMSE',loc='left',fontsize=11,fontweight='semibold',pad=12)
    for ax in axes:
        ax.spines[['top','right']].set_visible(False)
        ax.spines[['bottom','left']].set_color('#AAC0CB')
        ax.tick_params(labelsize=9)
        ax.set_axisbelow(True)
    handles = [Line2D([],[],lw=0,marker=m,color=z,label=k) for m,z,k in zip(marks,colors,labels)]
    fig.legend(handles=handles,ncol=4,loc='upper center',bbox_to_anchor=(.53,.99),frameon=False,fontsize=10)
    fig.text(.065,.045,'Distances use all 32,000 training frames.    '
             'The last two panels use three Lorenz batches or KS test perturbations. Switch counts vary by gate.',
             color='#435568',fontsize=9)
    fig.savefig(root/'readout.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    draw()
