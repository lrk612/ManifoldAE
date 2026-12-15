"""Show both costs of a wider overlap and compare fixed gates with the v7 weights."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from drift_report import AFTER,BEFORE,WIDTH
from plot_fiber import CASES,INK,TEAL,BLUE,ORANGE,primary
from report import HERE,rows


GREY = '#71869c'
TAGS = ('center',*BEFORE,*AFTER,*WIDTH)
LABELS = ['KS  ·  K 4 → 8','Lorenz  ·  K 8 → 15','Lorenz  ·  K 23 → 39']


def layout(title,explain,names=TAGS):
    fig,axes = plt.subplots(3,3,figsize=(13.5,14))
    fig.subplots_adjust(left=.133,right=.964,top=.873,bottom=.063,hspace=.29,wspace=.24)
    fig.text(.038,.952,title,weight='bold',color=INK,fontsize=18)
    fig.text(.038,.922,explain,color=INK,fontsize=11)
    for j,header in enumerate(LABELS):
        axes[0,j].set_title(header,pad=14,loc='left',color=INK,weight='bold',fontsize=13)
        for ax in axes[:,j]:
            ax.set_yticks(range(len(names)),names if j==0 else ['']*len(names))
            ax.set_ylim(len(names)-.45,-.56)
            ax.tick_params(length=0,labelsize=10,colors=INK,pad=6)
            ax.xaxis.set_major_locator(MaxNLocator(nbins=5))
            ax.set_axisbelow(True)
            ax.grid(axis='x',color='#dde5ea',lw=.6)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for t in ('wide','scalar','constant'):
                ax.axhline(names.index(t)-.5,color='#cfdae1',lw=.75)
    return fig,axes


def legend(fig,colors,names):
    handles = [Line2D([],[],marker='o',ms=7,color=c,linestyle='',label=t) for c,t in zip(colors,names)]
    fig.legend(handles=handles,loc='upper right',bbox_to_anchor=(.976,.977),ncol=len(handles),
               frameon=False,fontsize=10)


def quantities(raw,case,test):
    means = []
    for t in TAGS:
        a = [r for r in primary(raw,case,t) if r['test']==test]
        if len(a)!=(1 if case=='ks' else 8):
            means.append([np.nan]*4)
            continue
        count = lambda k:sum(int(r[k]) for r in a)
        means.append([count('after'),count('copies'),100*count('failed')/count('n'),
                      100*count('child_exit')/count('n')])
    return np.asarray(means).T


def seams(dest):
    raw = rows(dest/'drift_matched.csv')
    fig,axes = layout('How much overlap is needed?',
        'Top and middle show each fitted gate. Bottom compares failure rates under the same cap on child collisions.')
    legend(fig,(GREY,BLUE,ORANGE),('Parent pairs','Child copies','Child exit'))
    y = np.arange(len(TAGS))
    for j,(c,_) in enumerate(CASES):
        a = quantities(raw,c,'fit')
        b = quantities(raw,c,'matched')
        ax = axes[0,j]
        ax.hlines(y,a[0],a[1],lw=2,color='#bbcbd4')
        ax.scatter(a[0],y,color=GREY,s=26)
        ax.scatter(a[1],y,color=BLUE,s=26)
        ax.axvline(a[1,0],lw=1,ls='--',color=INK)
        ax.set_xlabel('Collisions   ·   dashed line = center cap',color=INK,labelpad=7)
        ax = axes[1,j]
        ax.barh(y,a[2]-a[3],height=.57,color=GREY)
        ax.barh(y,a[3],left=a[2]-a[3],height=.57,color=ORANGE)
        ax.set_xlabel('Switch failures (%)   ·   grey = all other causes',color=INK,labelpad=7)
        ax = axes[2,j]
        change = b[2]-b[2,0]
        ax.barh(y,change,height=.57,color=np.where(change<=0,TEAL,ORANGE))
        ax.axvline(0,lw=.85,color=INK)
        for i in np.flatnonzero(~np.isfinite(change)):
            ax.annotate('cap infeasible',(0,i),xytext=(4,-3),textcoords='offset points',
                        color=GREY,fontsize=9)
        ax.set_xlabel('At cap   ·   change vs. center (percentage points)',color=INK,labelpad=7)
    fig.savefig(dest/'drift_seams.png',dpi=162)
    plt.close(fig)


def baseline(dest):
    data = rows(dest/'drift_reference.csv')
    old = rows(dest/'drift_reference_samples.csv')
    samples = rows(dest/'drift_samples.csv')+[r for r in rows(dest/'handoff_samples.csv')
                                               if r['tag']=='axis_fit']
    names = ('v7','base','axis',*TAGS)
    fig,axes = layout('Reconstruction and generation',
        'Reference frames in the top row. The two lower rows show eight paired generation seeds per model. Smaller is better.',names)
    legend(fig,(TEAL,BLUE,GREY),('Soft','Hard','Paired seed'))
    y = np.arange(len(names))
    for j,(c,_) in enumerate(CASES):
        obs = {r['tag']:r for r in data if r['case']==c and r['split']=='reference'}
        ax = axes[0,j]
        for field,off,col in [('soft',-.11,TEAL),('hard',.11,BLUE)]:
            ax.scatter([float(obs[t][field]) for t in names],y+off,s=26,color=col)
        ax.set_xlabel('NRMSE   ·   '+('1,000 test frames' if c=='ks' else '10 held-out trajectories'),
                      color=INK,labelpad=7)
        target = 'ks' if c=='ks' else 'lorenz'
        ref = {r['seed']:r for r in old if r['name']==target and r['seed']!='20261129'}
        for ax,field,col in [(axes[1,j],'soft_w1',TEAL),(axes[2,j],'hard_w1',BLUE)]:
            for i,t in enumerate(names):
                a = ref if t=='v7' else {r['seed']:r for r in samples if r['tag']==t+'_fit' and r['case']==c}
                if a.keys()!=ref.keys() or len(a)!=8:
                    raise ValueError('Unpaired generation.')
                z = [float(a[k][field])-float(ref[k][field]) for k in sorted(a)]
                ax.scatter(z,i+np.linspace(-.18,.18,8),color=GREY,s=16,alpha=.55)
                ax.scatter(np.mean(z),i,color=col,marker='D',s=28,zorder=3)
            ax.axvline(0,lw=.8,ls='--',color=INK)
            ax.set_xlabel(field.split('_')[0].title()+' W1 minus v7   ·   diamond = mean',color=INK,labelpad=7)
    fig.savefig(dest/'drift_scores.png',dpi=162)
    plt.close(fig)


def plot(dest):
    seams(dest)
    baseline(dest)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    plot(p.parse_args().dest)
