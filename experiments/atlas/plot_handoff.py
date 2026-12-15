"""Collision accounting and handoff quality on the same trajectories and noise seeds."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator
import numpy as np

from handoff_report import MODES,PEAK
from plot_fiber import CASES,INK,TEAL,BLUE,ORANGE,panel,axis,primary
from report import HERE,rows


LABELS = MODES+PEAK
GREY = '#9baec1'


def sums(data,c,tags,keys):
    return np.array([[sum(int(r[k]) for r in primary(data,c,t)) for t in tags] for k in keys])


def collisions(folder):
    raw = [r for r in rows(folder/'handoff_roots.csv') if float(r['cutoff'])==0]
    labels = LABELS[1:]
    y = np.arange(len(labels))
    fig,axs = panel('Where did the collisions go?',
                   'Counts on a common search pool. Each column uses the original chart count. '
                   'Rows compare gates after decoder fitting.')
    for j,(c,_) in enumerate(CASES):
        tags = [t+'_fit' for t in labels]
        gone,add,agree,other,after,copies = sums(raw,c,tags,
                     ['lost','gained','accepted','disjoint','after','copies'])
        base = int(sums(raw,c,['base'],['before'])[0,0])
        ax = axs[0,j]
        ax.barh(y,-gone,color=BLUE,height=.54)
        ax.barh(y,add,color=ORANGE,height=.54)
        axis(ax,labels,j,'Removed  (−)     /     Added  (+)',integer=True)
        ax.margins(x=.08)
        ax = axs[1,j]
        ax.barh(y,other,color=TEAL,height=.54)
        ax.barh(y,agree-other,left=other,color=BLUE,height=.54)
        ax.barh(y,gone-agree,left=agree,color=GREY,height=.54)
        axis(ax,labels,j,'Removed pairs by handoff outcome',integer=True)
        ax = axs[2,j]
        ax.barh(y,after-base,color=np.where(after<=base,TEAL,ORANGE),height=.48)
        ax.scatter(copies-base,y,facecolor='white',edgecolor=INK,linewidth=1.4,s=37,zorder=4)
        axis(ax,labels,j,f'Change vs. {base} original pairs',integer=True)
        ax.margins(x=.12)
    fig.legend(handles=[Patch(color=TEAL,label='Distinct accurate winners, no shared chart'),
                        Patch(color=BLUE,label='Distinct accurate winners, shared chart'),
                        Patch(color=GREY,label='No accurate handoff')],
               loc='center',bbox_to_anchor=(.535,.574),ncol=3,fontsize=9,frameon=False)
    fig.text(.14,.296,'Bars count each pair once. Circles count it in every colliding child chart.',
             color=INK,fontsize=10)
    fig.savefig(folder/'handoff_pairs.png',dpi=164)
    plt.close(fig)


def quality(folder):
    scores = rows(folder/'handoff_readout.csv')
    samples = rows(folder/'handoff_samples.csv')
    fig,axs = panel('What changes at a switch?',
                   'Rates pool directional checks. Reconstruction uses the same frames. '
                   'Each dot in the bottom row compares one shared noise seed.')
    y = np.arange(len(LABELS))
    for j,(c,_) in enumerate(CASES):
        for fit,offset,col in [('',-.15,GREY),('_fit',.15,TEAL)]:
            tags = [t+fit for t in LABELS]
            failed,valid,missing,n = sums(scores,c,tags,['failed','valid','uncovered','n'])
            axs[0,j].barh(y+offset,50*failed/valid,color=col,height=.27)
            axs[1,j].barh(y+offset,100*missing/n,color=col,height=.27)
        name = ['Failed switch directions (%)','Frames without accurate support (%)']
        for i in (0,1):
            axis(axs[i,j],LABELS,j,name[i])
        ax = axs[2,j]
        def w1(tag):
            return {r['seed']:float(r['soft_w1']) for r in samples if r['case']==c and r['tag']==tag}
        base = w1('base_fit')
        for i,t in enumerate(LABELS):
            a = w1(t+'_fit')
            delta = 1000*np.array([a[k]-base[k] for k in sorted(base)])
            ax.scatter(delta,i+np.linspace(-.16,.16,len(delta)),s=14,color=GREY,alpha=.85)
            ax.scatter(delta.mean(),i,s=30,color=TEAL if delta.mean()<=0 else ORANGE,
                       marker='D',zorder=3)
        axis(ax,LABELS,j,'Soft W1 minus base_fit  (× 1,000)')
    fig.legend(handles=[Patch(color=GREY,label='Before decoder fitting'),
                        Patch(color=TEAL,label='After decoder fitting')],
               loc='center right',bbox_to_anchor=(.973,.956),ncol=2,frameon=False,fontsize=9)
    fig.text(.14,.296,'After fitting only. Diamonds mark the mean change over eight paired seeds.',
             color=INK,fontsize=10)
    fig.savefig(folder/'handoff_quality.png',dpi=164)
    plt.close(fig)


def tradeoff(folder):
    data = rows(folder/'handoff_margins.csv')
    fig,axes = plt.subplots(1,3,figsize=(12,4.85))
    fig.subplots_adjust(left=.073,right=.985,top=.718,bottom=.173,wspace=.26)
    fig.text(.035,.912,'The same reconstructions at different overlap widths',
             fontsize=16,color=INK,weight='bold')
    fig.text(.035,.846,'Each line follows one fixed decoder. The child penalty increases from '
             '1/8 to 2. Diamonds mark the fitted gate at 1.',fontsize=10.5,color=INK)
    for j,(c,caption) in enumerate(CASES):
        ax = axes[j]
        ax.set_title(caption,loc='left',pad=10,fontsize=12,weight='bold',color=INK)
        for t,color in zip(PEAK,(BLUE,TEAL,ORANGE)):
            r = primary(data,c,t+'_fit')
            points = []
            for f in (.125,.25,.5,1.,2.):
                group = [v for v in r if float(v['factor'])==f]
                hits = sum(int(v['after']) for v in group if v['role']=='internal')
                fail = 100*sum(int(v['failed']) for v in group)/sum(int(v['n']) for v in group)
                points.append((hits,fail))
            x,y = zip(*points)
            ax.plot(x,y,'o-',color=color,lw=1.6,ms=4,label=t)
            ax.scatter(x[3],y[3],marker='D',s=54,color=color,edgecolor='white',zorder=3)
        ax.set_xlabel('Remaining parent pairs',color=INK)
        if j==0:
            ax.set_ylabel('Failed switch directions (%)',color=INK)
        ax.set_ylim(bottom=0)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
        ax.tick_params(length=0,pad=6,labelsize=9.5,colors=INK)
        ax.grid(lw=.6,color='#dde4ea')
        ax.set_axisbelow(True)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='upper right',ncol=3,
               bbox_to_anchor=(.99,.972),frameon=False,fontsize=10)
    fig.savefig(folder/'handoff_margin.png',dpi=164)
    plt.close(fig)


def plot(folder):
    collisions(folder)
    quality(folder)
    tradeoff(folder)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    plot(p.parse_args().dest)
