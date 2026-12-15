"""Visualize held-out collisions, training-only selection and switch costs."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator,StrMethodFormatter

from plot_join import BLUE,RED,DARK,GRAY,save
from report import rows
from sector_report import subset

RESULT = Path(__file__).resolve().parent/'results'


def total(batch,key):
    return sum(int(r[key]) for r in batch)


def axes_style(ax):
    ax.spines[:].set_visible(False)
    ax.tick_params(colors=GRAY,labelsize=9,length=0,pad=6)
    ax.set_axisbelow(True)


def columns(ax,labels,values,colors,title):
    axes_style(ax)
    ax.set_title(title,loc='left',pad=12,fontsize=11)
    x = np.arange(len(labels))
    ax.barh(x,values,height=.53,color=colors)
    ax.set_yticks(x,labels)
    ax.xaxis.set_major_locator(MaxNLocator(4,integer=True))
    ax.xaxis.set_major_formatter(StrMethodFormatter('{x:,.0f}'))
    ax.grid(axis='x',color='#e1eaf1',linewidth=.8)
    ax.set_xlim(0,max(max(values),1)*1.28)
    ax.set_ylim(len(x)-.47,-.6)
    for i,n in enumerate(values):
        ax.annotate(f'{n:,}',(n,i),xytext=(4,0),textcoords='offset points',va='center',color=DARK,size=9)


def risks(path):
    audit = subset(rows(path/'sector_audit.csv'),part='test',clean=0)
    contacts = subset(rows(path/'sector_contacts.csv'),mode='diffusion')
    labels = ['Difference','Random','Nearest','Frozen','Signed','Bound','Edges']
    colors = [DARK,GRAY,GRAY,GRAY,BLUE,RED,BLUE]
    fig,axes = plt.subplots(1,3,figsize=(11.4,4.3))
    fig.subplots_adjust(left=.1,right=.97,wspace=.43,top=.78,bottom=.15)
    fig.text(.025,.96,'Do better secants remove crossings?',color=DARK,weight='bold',size=16)
    fig.text(.025,.89,'Lorenz   /   3 seeds   /   identical gates and candidate regions   /   smaller is better',
             color=GRAY,size=10)
    for i,(data,key,title) in enumerate([(audit,'rho_bad','Residual ratio ≥ 1'),
                                          (contacts,'top','Same-winner crossings'),
                                          (contacts,'top_over10','Input gap > 0.1 R')]):
        counts = [total(subset(data,arm=a.lower()),key) for a in labels]
        columns(axes[i],labels if not i else ['']*len(labels),counts,colors,title)
    fig.text(.1,.005,'Left   93,364,374 observation pairs',color=GRAY,size=9)
    fig.text(.445,.005,'Center and right   Hermite roots from 83,349,159 segment pairs',color=GRAY,size=9)
    save(fig,path/'sector_pairs.png')


def screen(path):
    selected = subset(rows(path/'sector_selection.csv'),arm='residual')
    cases = subset(rows(path/'sector_rescue.csv'),source='difference',arm='difference',group='forced',clean=0)
    fig,axes = plt.subplots(2,1,figsize=(10.6,4.7),sharex=True)
    fig.subplots_adjust(left=.10,right=.99,hspace=.48,top=.79,bottom=.16)
    fig.text(.025,.96,'Which charts need a second expert?',color=DARK,weight='bold',size=16)
    fig.text(.025,.89,'Each column is a parent expert. Blue marks selection by training observations alone.',
             color=GRAY,size=10)
    ids = [(str(s),str(k)) for s in (11,17,23) for k in range(8)]
    x = np.arange(24)+np.repeat([0,1,2],8)
    for j,(data,key,ylabel) in enumerate(((selected,'conflicts','Train pairs'),(cases,'n','Test collisions'))):
        ax = axes[j]
        axes_style(ax)
        values = [total(subset(data,seed=s,expert=k),key) for s,k in ids]
        if not j:
            colors = [BLUE if v else '#e3eaf0' for v in values]
        ax.bar(x,[max(v,.8) for v in values],width=.75,color=colors if not j else
               [RED if v and col!=BLUE else col for v,col in zip(values,colors)])
        ax.set_xlim(-.8,25.8)
        ax.set_ylim(0,max(values)*1.3)
        ax.set_ylabel(ylabel)
        ax.grid(axis='y',color='#e6edf2')
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.set_xticks(x,[str(i%8) for i in range(24)])
        for t,v in zip(x,values):
            if v:
                ax.annotate(str(v),(t,v),xytext=(0,4),textcoords='offset points',ha='center',color=DARK,size=9)
        for i in (8,17):
            ax.axvline(i,c='#bfd0dc',lw=1)
    for j,s in enumerate((11,17,23)):
        axes[1].text((3.5+9*j+.8)/26.6,-.46,f'Seed {s}',transform=axes[1].transAxes,ha='center',
                     color=DARK,fontsize=10,weight='bold')
    save(fig,path/'sector_screen.png')


def splits(path):
    data = rows(path/'sector_split.csv')
    arms = ['difference','continue','spatial','residual']
    labels = ['Difference','Continue','Spatial','Residual']
    colors = [GRAY,DARK,'#7a7990',BLUE]
    fig,axes = plt.subplots(1,3,figsize=(11,3.8))
    fig.subplots_adjust(left=.102,right=.98,wspace=.40,top=.74,bottom=.16)
    fig.text(.023,.96,'Reassigning the two states of a collision',color=DARK,weight='bold',size=16)
    fig.text(.023,.88,'Lorenz   /   3 training seeds   /   60,000 held-out frame evaluations',color=GRAY,size=10)
    for i,(key,title) in enumerate((('forced_isolated','Fully separated ↑'),
                                     ('top_over10','Severe crossings ↓'),('fail','Failed switches ↓'))):
        values = [total(subset(data,arm=a),key) for a in arms]
        if key=='top_over10':
            values = [v+total(subset(data,arm=a),'top_recovered_over10') for a,v in zip(arms,values)]
        columns(axes[i],labels if i==0 else ['']*4,values,colors,title)
    fig.text(.1,.002,'Left   Same 511 physical pairs',color=GRAY,size=9)
    fig.text(.405,.002,'Center   Main search + retries      Right   All observed frame switches',color=GRAY,size=9)
    save(fig,path/'sector_split.png')


def transfer(path):
    data = [r for r in rows(path/'sector_transfer.csv') if int(r['test_seed'])]
    fig,axes = plt.subplots(1,3,figsize=(11.3,4.4))
    fig.subplots_adjust(left=.147,right=.975,wspace=.22,top=.76,bottom=.19)
    fig.text(.025,.96,'Chart refinement on 30 new Lorenz trajectories',color=DARK,size=16,weight='bold')
    fig.text(.025,.884,'Each row averages three batches for one frozen model. Lower is better in all panels.',
             color=GRAY,size=10)
    ids = [(mode,seed) for mode in ('diffusion','clean') for seed in (11,17,23)]
    pos = np.array([0,1,2,3.75,4.75,5.75])
    for j,(ax,key,title) in enumerate(zip(axes,('soft','hard','c1_p95'),('Soft NRMSE','Hard NRMSE','Switch direction P95'))):
        axes_style(ax)
        ax.set_title(title,loc='left',fontsize=11,pad=12)
        ax.set_yticks(pos,[f'{m.capitalize()}    {s}' if not j else '' for m,s in ids])
        for i,(m,s) in enumerate(ids):
            v = [np.mean([float(r[key]) for r in subset(data,mode=m,seed=s,arm=a)])
                 for a in ('difference','residual')]
            ax.plot(v,[pos[i]]*2,color='#c0cfdb',lw=2.3)
            ax.scatter(v[0],pos[i],facecolors='white',edgecolors=DARK,s=52,lw=1.5,zorder=3)
            ax.scatter(v[1],pos[i],color=BLUE if v[1]<v[0] else RED,s=50,zorder=5)
        ax.set_xlim(0,.026 if j!=2 else .62)
        ax.set_ylim(6.3,-.6)
        ax.axhline(2.875,color='#c0cfdb',lw=.9)
        ax.grid(axis='x',color='#e3ebf1',lw=.8)
        ax.xaxis.set_major_locator(MaxNLocator(5))
    fig.text(.148,.024,'Open circles    Difference',color=DARK,size=10)
    fig.text(.452,.024,'Filled circles    Residual',color=BLUE,size=10)
    fig.text(.739,.024,'Orange    Regressed',color=RED,size=10)
    save(fig,path/'sector_transfer.png')


def examples(path):
    data = rows(path/'sector_examples.csv')
    fig,axes = plt.subplots(1,3,figsize=(11.6,4.8),sharey=True)
    fig.subplots_adjust(left=.079,right=.985,top=.76,bottom=.22,wspace=.13)
    fig.text(.029,.956,'A repaired collision and a remaining one',color=DARK,size=16,weight='bold')
    fig.text(.029,.887,'Held-out Lorenz   /   training seed 17   /   dots are true states, crosses are Hard reconstructions',
             color=GRAY,size=10)
    for ax,(case,method,title) in zip(axes,[
            ('baseline','difference','Before splitting'),
            ('baseline','residual','After splitting'),
            ('remaining','residual','Remaining conflict')]):
        axes_style(ax)
        ax.set_title(title,loc='left',fontsize=11,pad=12)
        ax.grid(color='#e3ebf1',lw=.8)
        ax.set_ylim(-.099,.099)
        ax.set_xlim(-.082,.082)
        ax.set_xticks([-.06,0,.06])
        ax.set_yticks([-.08,-.04,0,.04,.08])
        labels = []
        hit = subset(data,case=case,arm=method,step=0)
        shared = hit[0]['expert']==hit[1]['expert']
        for side,col in enumerate((BLUE,RED)):
            g = subset(data,case=case,arm=method,side=side)
            r = g[0]
            x,y,u,v = (float(r[key]) for key in ('x','y','rx','ry'))
            ax.plot([float(t['x']) for t in g[1:]],[float(t['y']) for t in g[1:]],color=col,lw=2.)
            ax.plot([x,u],[y,v],':',color=col,lw=1.7)
            ax.scatter(x,y,color=col,edgecolors='white',lw=1,s=63,zorder=3)
            if side==0 or not shared:
                ax.scatter(u,v,color=DARK,marker='x',s=80,lw=2.2,zorder=5)
            labels.append(f"Expert {r['expert']}    error {float(r['error']):.4f}")
        for j,label in enumerate(labels):
            ax.text(.02,-.23+.10*j,label,transform=ax.transAxes,size=9.5,color=(BLUE,RED)[j])
    axes[0].set_ylabel('Separation axis  /  R')
    fig.text(.08,.008,'Each observation plane preserves the full input gap. The first two panels use the same two states.',
             size=9,color=GRAY)
    save(fig,path/'sector_examples.png')


def plot(path=RESULT):
    with plt.rc_context({'axes.titleweight':'bold','axes.titlecolor':DARK,'axes.labelcolor':DARK,
                         'font.family':'DejaVu Sans'}):
        risks(path)
        screen(path)
        splits(path)
        transfer(path)
        examples(path)


if __name__=='__main__':
    plot()
