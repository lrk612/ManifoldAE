"""Paired audits of geometric changes, contact recovery and generation drift."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

from report import HERE,rows


TAGS = ('inverse','alone','frames','shared','room','split','double','forward','roll','forward_v','roll_v')
CASES = [('ks','KS  ·  bursts'),('l8','Lorenz  ·  K = 8'),('l23','Lorenz  ·  K = 23')]


def changes(data,c,t,k):
    def scores(key):
        return {r['seed']:float(r[k]) for r in data if r['case']==c and r['tag']==key}
    old,new = scores('refine'),scores(t)
    if len(new)!=8 or new.keys()!=old.keys():
        raise ValueError('Missing paired noise.')
    return np.array([new[u]-old[u] for u in sorted(new)])


def plot(dest):
    tests,trace,samples = [rows(dest/f'hinge_{key}.csv') for key in ('readout','trace','samples')]
    ink,blue,teal,orange,rose = '#192e44','#3360a5','#0b817a','#c55729','#983658'
    fig,axes = plt.subplots(3,3,figsize=(12.8,12.6))
    fig.subplots_adjust(left=.12,right=.974,top=.855,bottom=.096,wspace=.23,hspace=.35)
    fig.text(.043,.946,'Chart repair relative to equal-step fine-tuning',weight='bold',fontsize=18,color=ink)
    keys = [Patch(color=teal,label='Fewer crossings / recovered'),
            Patch(color=orange,label='More crossings / new failures'),
            Line2D([],[],marker='o',color=blue,label='Soft W1'),
            Line2D([],[],marker='s',color=rose,label='Hard W1')]
    fig.legend(handles=keys,ncol=4,frameon=False,loc='upper left',bbox_to_anchor=(.034,.932),
               labelcolor=ink,fontsize=10,handlelength=1.55)
    pos = np.arange(len(TAGS))
    for col,(case,title) in enumerate(CASES):
        a,b,d = axes[:,col]
        a.set_title(title,loc='left',fontsize=13,color=ink,weight='bold',pad=10)
        for ax in (a,b,d):
            if ax!=d:
                ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=True))
            ax.set_axisbelow(True)
            ax.set_ylim(len(pos)-.45,-.6)
            ax.set_yticks(pos,TAGS if col==0 else ['']*len(pos))
            ax.tick_params(colors=ink,length=0,pad=5,labelsize=10)
            ax.axhline(6.5,ls=':',color='#a0abb9')
            ax.grid(axis='x',lw=.6,color='#e2e7eb')
            ax.axvline(0,color='#8494a4',lw=.9)
            for spine in ax.spines.values():
                spine.set_visible(False)

        def total(records,tag,field):
            return sum(int(r[field]) for r in records if r['case']==case and r['tag']==tag
                       and (case!='ks' or r['split']=='bursts') and r.get('reference','refine')=='refine')

        count = total(tests,'refine','roots')
        diff = [total(tests,t,'roots')-count for t in TAGS]
        a.barh(pos,diff,color=[teal if x<=0 else orange for x in diff],height=.6)
        pad = max(map(abs,diff))*.038
        for y,x in enumerate(diff):
            a.text(x+(pad if x>0 else -pad),y,f'{x:+d}' if x else '0',ha='left' if x>0 else 'right',
                   color=ink,va='center',fontsize=10)
        a.set_xlim(min(0,min(diff))-5.3*pad,max(0,max(diff))+4.5*pad)
        a.set_xlabel(f'Change in crossings  ·  reference {count}',color=ink)
        fixed = [total(trace,t,'recovered') for t in TAGS]
        new = [total(trace,t,'added') for t in TAGS]
        b.barh(pos,[-x for x in new],height=.55,color=orange)
        b.barh(pos,fixed,height=.55,color=teal)
        offset = max(fixed+new)*.035
        for y,(u,v) in enumerate(zip(new,fixed)):
            for sign,n in [(-1,u),(1,v)]:
                if n:
                    b.text(sign*(n+offset),y,str(n),ha='left' if sign>0 else 'right',color=ink,
                           va='center',fontsize=10)
        b.set_xlim(-max(new)-5*offset,max(fixed)+5*offset)
        b.xaxis.set_major_formatter(lambda x,_:f'{abs(x):g}')
        b.set_xlabel('New failures    /    Recovered directions',color=ink)
        for j,(key,color,marker) in enumerate([('soft_w1',blue,'o'),('hard_w1',rose,'s')]):
            for i,t in enumerate(TAGS):
                v = changes(samples,case,t,key)*1000
                y = i-.155+j*.31
                d.plot([v.min(),v.max()],[y,y],color=color,lw=1.1,alpha=.8)
                d.scatter([v.mean()],[y],s=24,c=color,marker=marker,zorder=4)
        d.set_xlabel('Change in W1  (× 10⁻³)',color=ink)
    fig.text(.027,.025,'Axes vary by column. W1 markers show the mean and lines span eight paired noise seeds. '
             'The lower four methods add replay to shared.',
             color='#465b70',fontsize=8.7)
    fig.savefig(dest/'hinge_transfer.png',dpi=140,facecolor='white')
    plt.close(fig)


def margins(dest):
    # The shaded input range is still inside both charts.
    data = rows(dest/'hinge_surface.csv')
    labels = ['Circle','Sphere','Torus','Möbius','Klein']
    names = ['circle','sphere','torus','mobius','klein']
    ink,teal,orange,gray = '#192e44','#0b817a','#c55729','#78879d'
    fig,(a,b) = plt.subplots(1,2,figsize=(11,4.95),gridspec_kw={'width_ratios':[1.,1.25]})
    fig.subplots_adjust(left=.076,right=.963,bottom=.208,top=.758,wspace=.405)
    fig.text(.046,.91,'A fixed limit can penalize exact reconstruction',color=ink,fontsize=17,weight='bold')
    for ax in (a,b):
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e5e9ef',lw=.8)
        ax.tick_params(colors=ink,length=0,pad=5,labelsize=9.8)
        for spine in ax.spines.values():
            spine.set_visible(False)
    a.set_title('Allowed deficit after decoding',loc='left',color=ink,fontsize=12,pad=16)
    x = np.linspace(0,.5,200)
    a.fill_between(x,.25,x,where=x>.25,color='#fbe3d6')
    a.plot(x,x,color=gray,linestyle='--',label='Exact reconstruction')
    a.plot(x,np.full_like(x,.25),color=orange,lw=2.3,label='Fixed')
    a.plot(x,.25+.5*x,color=teal,lw=2.3,label='Half of available margin')
    a.set_xlim(0,.51)
    a.set_ylim(0,.52)
    a.set_xlabel('Input deficit',color=ink)
    a.set_ylabel('Output deficit',color=ink)
    a.text(.445,.287,'Conflict',ha='center',color='#984125',fontsize=9)
    a.legend(frameon=False,fontsize=9,loc='upper left',labelcolor=ink)
    b.set_title('Mesh transitions leaving the target chart',loc='left',color=ink,fontsize=12,pad=16)
    pos = np.arange(5)
    b.set_yticks(pos,labels)
    b.set_ylim(4.6,-.6)
    limit = 0
    for key,name,color,offset in [('refine','Fine-tuning',gray,-.25),('frames','Fixed',orange,0),
                                  ('room','Half margin',teal,.25)]:
        n = [sum(int(r['outside']) for r in data if r['name']==c and r['tag']==key) for c in names]
        b.barh(pos+offset,n,color=color,height=.208,label=name)
        for i,v in enumerate(n):
            b.text(v+.75,i+offset,str(v),color=ink,va='center',fontsize=9)
        limit = max(limit,max(n))
    b.set_xlim(0,limit*1.115)
    b.legend(frameon=False,fontsize=9,loc='upper right',labelcolor=ink)
    b.set_xlabel('Count across three training seeds',color=ink)
    fig.text(.043,.05,'Deficit = highest router score minus the lower score of the two charts.  '
             'The overlap requires an input deficit below 0.5.',color='#45586e',fontsize=9.4)
    fig.savefig(dest/'hinge_margin.png',dpi=150,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    dest = p.parse_args().dest
    plot(dest)
    margins(dest)
