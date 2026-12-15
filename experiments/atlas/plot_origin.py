"""Visual comparison at fixed chart dimension and training budgets."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from origin_report import NAMES,SEEDS,rows

LABELS = ('Circle','Sphere','Torus','Möbius','Klein')
INK = '#193245'
GRAY = '#667887'
TEAL = '#008471'
BLUE = '#305ca1'
GOLD = '#ce6b1d'
ARMS = [('clean','original'),('clean','distilled'),('diffusion','original'),('diffusion','distilled')]


def read(path,table):
    return rows(path/f'origin_{table}.csv')


def value(r,key):
    if key=='rate':
        return 100*float(r['normal_flips'])/float(r['n'])
    return float(r[key])


def by_seed(table,arm,key):
    mode,stage = arm
    source = 'originP2' if stage=='original' else 'originD2'
    # Noise records identify the stage by their Phase 2 directory. Alignment
    # records already carry the stage, and their source refers to Phase 1.
    selected = [r for r in table if r['mode']==mode and r.get('probe','transfer')=='transfer'
                and (r['stage']==stage if 'stage' in r else r['source']==source)]
    return np.array([[np.mean([value(r,key) for r in selected if r['name']==name and
                               int(r['seed'])==seed]) for seed in SEEDS] for name in NAMES])


def figure(title,sub,labels,colors):
    fig,axes = plt.subplots(2,2,figsize=(12.3,8.4))
    fig.subplots_adjust(left=.092,right=.97,top=.772,bottom=.09,hspace=.44,wspace=.23)
    fig.text(.04,.949,title,weight='bold',fontsize=18,color=INK)
    fig.text(.04,.906,sub,fontsize=11,color=INK)
    handles = [Line2D([],[],marker='o',linestyle='',ms=7,color=c,label=s) for c,s in zip(colors,labels)]
    fig.legend(handles=handles,frameon=False,loc='upper left',bbox_to_anchor=(.032,.895),
               ncol=len(labels),columnspacing=2.2,fontsize=10,handletextpad=.38)
    return fig,axes.flat


def panel(ax,title,groups,colors,log=True):
    ax.set_title(title,loc='left',color=INK,weight='bold',pad=9,fontsize=12)
    ax.tick_params(length=0,pad=6,labelsize=10,colors=INK)
    ax.grid(axis='y',color='#d9e2e7',lw=.8)
    ax.set_axisbelow(True)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(5),LABELS)
    ax.set_xlim(-.51,4.51)
    for off,data,c in zip(np.linspace(-.24,.24,len(groups)),groups,colors):
        if not np.isfinite(data).all() or (log and np.min(data)<=0):
            raise ValueError(f'Invalid data in {title}')
        x = np.arange(5)+off
        ax.vlines(x,data.min(1),data.max(1),lw=1.8,color=c)
        ax.scatter(x,data.mean(1),s=38,color=c,zorder=3,linewidths=.5,edgecolors='white',clip_on=False)
    if log:
        ax.set_yscale('log')
        ax.tick_params(which='minor',length=0)
    else:
        ax.set_ylim(bottom=0)
    ax.margins(y=.15)
    if log:
        lo,hi = ax.get_ylim()
        ticks = [v*10.**i for i in range(-7,3) for v in (1,2,5) if lo<=v*10.**i<=hi]
        if len(ticks)>=3:
            ax.set_yticks(ticks[::2] if len(ticks)>7 else ticks)
    ax.yaxis.set_major_formatter(FuncFormatter(lambda z,_:f'{z:.4g}'))


def geometry(path):
    labels = ['Clean AE','Clean AE + response','Diffusion','Diffusion + response']
    colors = (GRAY,GOLD,BLUE,TEAL)
    fig,axes = figure('Where does the network suppress normal noise?',
        'Dots show means across three training seeds. Lines span their range. Each model uses 4d experts.',labels,colors)
    for ax,(title,table,key) in zip(axes,[
        ('Encoder  ·  native normal / tangent gain','features','native_ratio'),
        ('Expert  ·  normal gain with routing held fixed','normal','normal_gain'),
        ('Soft  ·  change from adding normal noise','noise','soft_normal'),
        ('Gate  ·  switches due to normal noise (%)','noise','rate')]):
        raw = read(path,table)
        groups = [by_seed(raw,a,key) for a in ARMS]
        panel(ax,title,groups,colors,key!='rate')
    fig.savefig(path/'origin_response.png',dpi=155,facecolor='white')
    plt.close(fig)


def scores(path):
    labels = ['v7  (2d)','Diffusion','+ response','+ alignment','+ both']
    colors = (GRAY,BLUE,'#93539d',GOLD,TEAL)
    fig,axes = figure('Clean reconstruction and unconditional generation',
        'Training-seed means and ranges. Four diffusion models use 4d experts. W1 averages three paired noise draws.',
        labels,colors)
    refs,geo,draws,split,align,strong = (read(path,t) for t in
                                       ('v7','geometry','generation','switch','align','strong'))
    for route in ('soft','hard'):
        groups = [np.array([[float(r[route]) for r in refs if r['name']==name] for name in NAMES])]
        groups += [by_seed(geo,a,route) for a in ARMS[2:]]
        groups += [by_seed([dict(r,stage=r['arm']) for r in align],a,route)
                   for a in ARMS[2:]]
        panel(next(axes),route.capitalize()+'  ·  clean NRMSE',groups,colors)
        samples = []
        for gen,stage in [(draws,'reference'),(split,'original'),(split,'distilled'),
                          (strong,'original'),(strong,'distilled')]:
            trained = [1] if stage=='reference' else SEEDS
            samples.append(np.array([[np.mean([float(r['w1']) for r in gen if r['system']==name
                and r['stage']==stage and r['mode']==route and int(r['seed'])==seed])
                for seed in trained] for name in NAMES]))
        panel(next(axes),route.capitalize()+'  ·  native W1 with original early denoiser',samples,colors,False)
    fig.savefig(path/'origin_scores.png',dpi=155,facecolor='white')
    plt.close(fig)


def witnesses(path,source):
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('position',[BLUE,'#74c5b7',GOLD])
    fig,axes = plt.subplots(2,3,figsize=(12,7.9))
    fig.subplots_adjust(left=.13,right=.98,top=.79,bottom=.065,hspace=.23,wspace=.18)
    fig.text(.04,.943,'Two distinct observations receive the same local coordinates',
             color=INK,weight='bold',fontsize=17)
    fig.text(.04,.895,'Only points with the same winning expert in both models are shown. '
             'Color follows position along the marked pair.',color=INK,fontsize=10.5)
    for ax,title in zip(axes[0],('Observation projection','Initial alignment 0.05','Initial alignment 0.5')):
        ax.set_title(title,fontsize=12,weight='bold',color=INK,pad=12)
    for i,name in enumerate(('torus','klein')):
        with np.load(source/f'{name}.npz') as data:
            obs = data['obs']
            c = (obs[2:,0]-obs[0,0])/(obs[1,0]-obs[0,0])
            order = np.random.default_rng(1).permutation(len(c))
            axes[i,0].text(-.08,.5,f"{name.capitalize()}\nseed {int(data['seed'])}\nexpert {int(data['expert'])}",
                          ha='right',va='center',transform=axes[i,0].transAxes,color=INK,fontsize=11)
            for ax,key in zip(axes[i],('obs','original','strong')):
                a = data[key]
                points = a[2:][order]
                ax.scatter(*points.T,c=c[order],vmin=0,vmax=1,cmap=cmap,s=3.2,alpha=.68,lw=0)
                ax.set_aspect('equal',adjustable='datalim')
                ax.set_xticks([])
                ax.set_yticks([])
                ax.margins(.15)
                for spine in ax.spines.values():
                    spine.set_color('#dbe5eb')
                dz = np.linalg.norm(a[0]-a[1])
                if key=='original':
                    ax.scatter(*a[0],s=184,fc=GOLD,ec='white',lw=1.6,zorder=4)
                    ax.scatter(*a[0],s=49,fc=BLUE,ec='white',lw=1.0,zorder=5)
                else:
                    ax.plot(*a[:2].T,color=INK,lw=1,ls='--')
                    ax.scatter(*a[:2].T,c=[BLUE,GOLD],s=85,ec='white',lw=1.7,zorder=4)
                label = 'Distance < 1e−10' if dz<1e-10 else f'Distance {dz:.4f}'
                ax.text(.5,-.075,label,ha='center',va='center',transform=ax.transAxes,color=INK,fontsize=10.5)
    fig.savefig(path/'origin_witness.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results',type=Path,default=Path('results'))
    p.add_argument('--witness',type=Path,default=Path('out/originWitness'))
    args = p.parse_args()
    geometry(args.results)
    scores(args.results)
    witnesses(args.results,args.witness)
