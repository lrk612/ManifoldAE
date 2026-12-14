"""Paired changes at visible switches and secant failures on unseen Lorenz trajectories."""
from math import log1p
from pathlib import Path

import matplotlib.pyplot as plt

from landing_report import LAND,NEW,SHIELD
from report import HERE,rows


TAGS = LAND+SHIELD[2:]
CASES = ('l8','l23')


def counts(folder):
    ties = [r for r in rows(folder/'landing_claims.csv')
            if r['split'] in NEW and r['case'] in CASES and r['part']=='tie']
    charts = [r for r in rows(folder/'landing_charts.csv')
              if r['split'] in NEW and r['case'] in CASES]
    groups = {}
    for tag in TAGS:
        fail,lost,saved,n = [sum(int(r[k]) for r in ties if r['tag']==tag)
                             for k in ('all_fail','all_lost','all_rescued','n')]
        bad,pairs = [],[]
        for case in CASES:
            t = [r for r in ties if r['tag']==tag and r['case']==case]
            c = [r for r in charts if r['tag']==tag and r['case']==case]
            sites = [(r['split'],int(r['expert'])) for r in c]
            if (sorted(r['split'] for r in t)!=sorted(NEW) or
                    sorted(sites)!=sorted((s,k) for s in NEW for k in range(int(case[1:])))):
                raise ValueError(f'Incomplete or repeated records for {case}, {tag}.')
            bad.append(sum(int(r['test_bad']) for r in c))
            pairs.append(sum(int(r['test_pairs']) for r in c))
        groups[tag] = fail,lost,saved,bad
        if tag=='base':
            support = n,pairs
        if (n,pairs)!=support or fail!=groups['base'][0]+lost-saved:
            raise ValueError(f'Unpaired tests for {tag}.')
    return groups,*support


def plot(folder:Path):
    data,n,pairs = counts(folder)
    ink,muted = '#172f42','#4e657b'
    orange,teal = '#b84f20','#007c70'
    blue,purple = '#24609b','#76519d'
    fig,(left,right) = plt.subplots(1,2,figsize=(11.8,6.45),gridspec_kw={'width_ratios':[1.16,1]})
    fig.subplots_adjust(left=.123,right=.967,bottom=.17,top=.801,wspace=.29)
    for ax,title in [(left,'Directed handoffs at gate ties'),(right,'Within-chart secant violations')]:
        ax.set_ylim(len(TAGS)-.52,-.52)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,pad=6,labelsize=9,labelcolor=muted)
        ax.grid(axis='x',color='#dce6ec',lw=.7)
        ax.set_axisbelow(True)
        for j in range(0,len(TAGS),2):
            ax.axhspan(j-.5,j+.5,fc='#e5eef4' if j==0 else '#f3f7f9',ec='none',zorder=-1)
        ax.text(0,1.16,title,transform=ax.transAxes,color=ink,weight='bold',size=12.5)
    left.set_xlim(-52,232)
    left.set_xticks([-25,0,50,100,150,200],['25','0','50','100','150','200'])
    left.axvline(0,color='#8092a1',lw=1)
    left.text(0,1.058,'New failures',transform=left.transAxes,color=orange,weight='bold',size=10)
    left.text(.28,1.058,'Rescued',transform=left.transAxes,color=teal,weight='bold',size=10)
    left.text(1.071,1.058,'Failed',ha='center',transform=left.transAxes,color=ink,weight='bold',size=10)
    ticks = (0,1,3,10,30,100,300)
    right.set_xlim(-.12,6.75)
    right.set_xticks([log1p(t) for t in ticks],[str(t) for t in ticks])
    for j,color in enumerate((blue,purple)):
        right.text(.5*j,1.058,f'K = {CASES[j][1:]}',color=color,weight='bold',size=10,
                   transform=right.transAxes)
        right.text(.5*j+.16,1.058,f'{pairs[j]:,} pairs',color=muted,size=9,transform=right.transAxes)
    for i,tag in enumerate(TAGS):
        failed,lost,saved,bad = data[tag]
        if lost>28 or saved>208 or max(bad)>410:
            raise ValueError(f'Adjust the plotting range for {tag}.')
        for x,label in [(-.043,tag),(1.071,str(failed))]:
            left.text(x,i,label,transform=left.get_yaxis_transform(),ha='right' if x<0 else 'center',
                      va='center',color=ink,size=10.5,weight='bold' if i==0 else 'normal')
        for sign,value,color in [(-1,lost,orange),(1,saved,teal)]:
            left.barh(i,sign*value,.43,color=color,zorder=2)
            left.text(sign*(value+4),i,str(value),color=color,va='center',
                      ha='right' if sign<0 else 'left',size=9.6)
        for j,(color,marker) in enumerate(((blue,'o'),(purple,'s'))):
            x,y = log1p(bad[j]),i+(j-.5)*.42
            right.plot([0,x],[y,y],lw=1.6,color=color,alpha=.55)
            right.scatter(x,y,s=30,color=color,marker=marker,edgecolor='white',lw=.55,zorder=3)
            right.text(x+.15,y,str(bad[j]),size=9.3,va='center',color=color)
    fig.text(.025,.95,'LORENZ    /    HELD-OUT SEEDS  '+'  +  '.join(NEW),
             color=muted,weight='bold',size=9.5)
    fig.text(.025,.064,f'{n:,} directed handoffs pooled over both K values. '
             'Changes are relative to base. Failed counts include new failures.',color=ink,size=9.15)
    fig.text(.025,.027,'A handoff passes when the decoded point stays in both charts and its error is at most 0.05. '
             'Secant counts use log(1 + count) spacing.',color=muted,size=9.15)
    fig.savefig(folder/'landing.png',dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
