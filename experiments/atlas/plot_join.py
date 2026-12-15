"""Plot measured chart failures and paired readouts from the exported tables."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator

from report import rows

RESULT = Path(__file__).resolve().parent/'results'
BLUE,RED,DARK,GRAY = '#116da0','#c65321','#182e42','#66798a'


def decor(ax):
    ax.spines[['right','top']].set_visible(False)
    ax.spines[['left','bottom']].set_color('#b7c6cf')
    ax.tick_params(colors=GRAY,labelsize=9,length=3)
    ax.set_axisbelow(True)
    ax.grid(color='#e4ebf0',lw=.7)
    ax.xaxis.set_major_locator(MaxNLocator(5))
    ax.yaxis.set_major_locator(MaxNLocator(5))


def save(fig,path):
    fig.savefig(path,dpi=175,facecolor='white',bbox_inches='tight',pad_inches=.18)
    plt.close(fig)


def collision(path):
    data = rows(path/'join_witness.csv')
    blocks = [[r for r in data if r['branch']==side] for side in ('0','1')]
    hits = [next(r for r in b if r['root']=='1') for b in blocks]
    dist = float(hits[1]['y'])-float(hits[0]['y'])
    fig,(a,b) = plt.subplots(1,2,figsize=(10.6,4.4))
    fig.subplots_adjust(left=.09,right=.975,bottom=.17,top=.79,wspace=.33)
    fig.text(.04,.97,'Two states in the same winning chart',color=DARK,size=16,weight='bold')
    caption = f"Lorenz   /   seed {hits[0]['seed']}   /   expert {hits[0]['expert']}   /   difference loss"
    fig.text(.04,.91,caption,color=GRAY,size=10)
    for ax in (a,b):
        decor(ax)
        ax.set_aspect('equal',adjustable='datalim')
    a.set_title('Observation plane',loc='left',pad=11)
    a.set_xlabel('Transverse displacement  /  R')
    a.set_ylabel('Separation axis  /  R')
    b.set_title('Expert coordinates',loc='left',pad=11)
    b.set_xlabel('$z_1$')
    b.set_ylabel('$z_2$')
    def xy(r,key):
        return np.array([float(r[k]) for k in key])
    for i,(part,hit,col) in enumerate(zip(blocks,hits,[BLUE,RED])):
        line = sorted((r for r in part if r['root']=='0'),key=lambda r:float(r['fraction']))
        for ax,keys in ((a,('x','y')),(b,('z1','z2'))):
            u = np.stack([xy(r,keys) for r in line])
            ax.plot(*u.T,c=col,lw=2.1,solid_capstyle='round')
        p = xy(hit,('x','y'))
        a.scatter(*p,s=64,c=col,edgecolors='white',lw=1,zorder=4)
        a.annotate('AB'[i],p,xytext=(5,8 if i else -15),textcoords='offset points',
                   color=col,weight='bold')
    a.plot([0,0],[float(r['y']) for r in hits],ls=':',c=GRAY,lw=1.5,zorder=1)
    a.scatter(*xy(hits[0],('rx','ry')),marker='*',s=150,c=DARK,edgecolors='white',lw=.7,zorder=4)
    a.margins(.26,.20)
    b.scatter(*xy(hits[0],('z1','z2')),s=118,facecolors='none',edgecolors=DARK,lw=1.4,zorder=4)
    b.margins(.21,.21)
    fig.text(.09,.013,f'Input gap  {dist:.5f} R      ★  Shared reconstruction',color=DARK,size=10)
    fig.text(.586,.013,'Code gap  < 1e−10      ○  Crossing',color=DARK,size=10)
    save(fig,path/'join_witness.png')


def comparison(path):
    flow = rows(path/'join_flow.csv')
    samples = [r for r in rows(path/'join_samples.csv') if r['name']=='lorenz' and r['mode']=='soft']
    arms = ['start','dual','common','difference','secant','joint']
    fig,axes = plt.subplots(1,3,figsize=(11.2,4.4),sharey=True)
    fig.subplots_adjust(top=.77,bottom=.12,left=.12,right=.97,wspace=.17)
    fig.text(.045,.96,'Fixed routing on held-out Lorenz trajectories',color=DARK,size=16,weight='bold')
    fig.text(.045,.89,'Three training seeds   /   3,544 switches in total   /   lower is better',color=GRAY,size=10)
    for ax,title in zip(axes,('Two-sided failures (%)','Directional mismatch (P95)','Soft generation (W1)')):
        decor(ax)
        ax.set_title(title,loc='left',pad=11)
        ax.yaxis.grid(False)
        ax.set_ylim(len(arms)-.48,-.62)
        ax.tick_params(axis='y',length=0,pad=9,labelcolor=DARK,labelsize=10)
    axes[0].set_yticks(range(len(arms)),[a.capitalize() for a in arms])
    for i,arm in enumerate(arms):
        records = [r for r in flow if r['arm']==arm]
        y = [100*float(r['fail'])/float(r['switches']) for r in records]
        z = [float(r['c1_p95']) for r in records]
        for ax,values in zip(axes[:2],(y,z)):
            ax.plot([min(values),max(values)],[i,i],c='#9ab5c4',lw=2)
            ax.scatter(values,[i]*len(values),s=28,facecolor='white',edgecolor=BLUE,zorder=3)
            ax.scatter(np.mean(values),i,s=42,marker='D',color=DARK,zorder=4)
        def score(recal):
            data = [r for r in samples if r['arm']==arm and int(r['recalibrated'])==int(recal or arm=='start')]
            key = 'start_w1' if arm=='start' and not recal else 'w1'
            return np.mean([float(r[key]) for r in data])
        raw,tuned = score(False),score(True)
        axes[2].plot([raw,tuned],[i,i],c='#bcc6cf',lw=2)
        axes[2].scatter(raw,i,s=40,facecolor='white',edgecolor=RED,lw=1.6,zorder=3)
        axes[2].scatter(tuned,i,s=32,color=BLUE,zorder=4)
    def marker(color,symbol,hollow):
        return Line2D([],[],marker=symbol,ls='',mec=color,mfc='white' if hollow else color,ms=6)
    fig.legend([marker(BLUE,'o',True),marker(DARK,'D',False)],['Per seed','Mean'],
               loc='lower left',bbox_to_anchor=(.117,-.046),frameon=False,ncol=2)
    fig.legend([marker(RED,'o',True),marker(BLUE,'o',False)],['Original','Recalibrated'],
               loc='lower right',bbox_to_anchor=(.992,-.046),frameon=False,ncol=2)
    save(fig,path/'join_comparison.png')


def plot(path=RESULT):
    with plt.rc_context({'axes.titleweight':'bold','axes.titlesize':11,'axes.titlecolor':DARK,
                         'axes.labelcolor':DARK,'font.family':'DejaVu Sans'}):
        collision(path)
        comparison(path)


if __name__=='__main__':
    plot()
