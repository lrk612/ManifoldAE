"""Paired tests of fixed switch locations, warm starts and training data changes."""
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from plot_join import BLUE, RED, GRAY, DARK, decor, save
from report import rows
from sector_report import subset

RESULT = Path(__file__).resolve().parent/'results'
PREFIX = 'chord_transfer_'
SETS = ('1','452001','452002')
COLORS = (BLUE,RED,'#228267')


def get(root,key):
    return rows(root/(PREFIX+key+'.csv'))


def count(data,key):
    return sum(int(r[key]) for r in data)


def start(title,caption,n=3,w=11.6):
    fig,axes = plt.subplots(1,n,figsize=(w,4.28))
    fig.subplots_adjust(top=.755,bottom=.19,left=.06,right=.977,wspace=.31)
    fig.text(.018,.966,title,color=DARK,fontsize=15,weight='bold')
    fig.text(.018,.9,caption,color=GRAY,fontsize=10)
    for ax in axes:
        decor(ax)
    return fig,axes


def series(axes,arms,data,metrics,titles):
    x = np.arange(len(arms))
    for ax,metric,title in zip(axes,metrics,titles):
        for d,color in zip(SETS,COLORS):
            values = [metric(subset(data,data_seed=d,arm=a)) for a in arms]
            ax.plot(x,values,'o-',color=color,lw=1.85,ms=5)
        ax.set_title(title,fontsize=11,loc='left',color=DARK)
        ax.set_xticks(x,[a.title() for a in arms],rotation=18,ha='right')
        ax.margins(x=.075,y=.18)


def key(fig):
    fig.legend([Line2D([],[],marker='o',lw=2,color=c) for c in COLORS],
               ['Training set '+d for d in SETS],loc='lower center',frameon=False,
               ncol=3,fontsize=9,labelcolor=DARK,bbox_to_anchor=(.5,-.02))


def switches(path):
    data = get(path,'split')
    for batch,arms,label in [(451174,['residual','double','local','plane'],'directions'),
                             (451175,['residual','plane','tail','guard'],'tail')]:
        g = subset(data,test_seed=batch,mode='diffusion',arm='residual')
        fig,axes = start('Lorenz   /   Same gate, different chart losses',
                         f"Test {batch}    |    {count(g,'switches'):,} matched switches across 9 models    |    3 seeds per training set")
        series(axes,arms,subset(data,test_seed=batch,mode='diffusion'),
               [lambda a:mean(float(r['c1_p95']) for r in a),
                lambda a:100*count(a,'fail')/count(a,'switches'),
                lambda a:100*count(a,'forced_isolated')/count(a,'forced_original')],
               ['Endpoint direction gap, P95','Two-sided failures (%)','Original pairs resolved (%)'])
        axes[-1].set_ylim(0,106)
        key(fig)
        save(fig,path/(PREFIX+label+'.png'))


def pairing(path):
    g = subset(get(path,'split'),test_seed=451174,mode='diffusion')
    samples = get(path,'samples')
    v7 = get(path,'v7')
    fig,axes = start('Lorenz   /   Chart splits on held-out trajectories',
                     'One point per training run    |    W1 averaged over 3 paired noise draws    |    Lower is better')
    for ax,label in zip(axes,['Top-1 collisions above 0.10 R','Hard NRMSE','Hard W1']):
        ax.set_title(label,loc='left',fontsize=11,color=DARK)
        ax.set_xticks(range(3),['Train '+d for d in SETS])
        ax.set_xlim(-.48,2.48)
    axes[0].set_yscale('symlog',linthresh=1)
    axes[0].set_yticks([0,1,10,100,1000],['0','1','10','100','1,000'])
    for x,d in enumerate(SETS):
        for seed,offset in zip((11,17,23),(-.052,0,.052)):
            xy = []
            for arm in ('difference','residual'):
                r, = subset(g,data_seed=d,seed=seed,arm=arm)
                s = subset(samples,data_seed=d,seed=seed,arm=arm,mode='hard')
                xy.append([int(r['top_over10'])+int(r['top_recovered_over10']),float(r['hard']),
                           mean(float(t['w1']) for t in s)])
            for ax,(base,new) in zip(axes,zip(*xy)):
                xs = np.array([x-.2,x+.09])+offset
                ax.plot(xs,[base,new],color='#b7c6cf',lw=1.25,zorder=1)
                ax.scatter(xs,[base,new],c=[GRAY,BLUE],s=25,linewidths=0,zorder=2)
        for ax,k in zip(axes[1:],['nrmse','w1']):
            v = mean(float(r[k]) for r in subset(v7,data_seed=d,mode='hard'))
            ax.scatter(x+.315,v,marker='D',s=27,color=RED,zorder=2)
    fig.legend([Line2D([],[],marker=m,ls='',color=c) for m,c in [('o',GRAY),('o',BLUE),('D',RED)]],
               ['K8 Difference','Residual split','K4 v7, seed 1 (error metrics only)'],
               loc='lower center',frameon=False,ncol=3,labelcolor=DARK,fontsize=9)
    save(fig,path/(PREFIX+'split.png'))

def noise(path):
    data = subset(get(path,'noise'),arm='difference')
    fig,axes = start('Lorenz   /   Noise outside the observation span',
                     'K8D2    |    Same noise and 20,000 evaluation points per pair    |    Each line joins one matched run')
    for ax,label,field in zip(axes,['Encoder gain ratio','Changed winners per 20,000','Hard NRMSE, full noise'],
                             ['h_ratio','complement_flips','hard_full']):
        ax.set_title(label,loc='left',fontsize=11,color=DARK)
        ax.set_xticks([0,1],['Clean','Diffusion'])
        ax.set_xlim(-.22,1.22)
        for d,color in zip(SETS,COLORS):
            for seed in (11,17,23):
                pair = subset(data,data_seed=d,seed=seed)
                v = [float(subset(pair,mode=m)[0][field]) for m in ('clean','diffusion')]
                ax.plot([0,1],v,'o-',lw=1.25,color=color,alpha=.82,ms=4)
    key(fig)
    save(fig,path/(PREFIX+'noise.png'))


def controls(path):
    geo = get(path,'geometry')+subset(rows(path/'join_geometry.csv'),arm='difference')
    fig,axes = start('Analytic manifolds   /   Fixed charts',
                     'Mean over four runs per system    |    Ratios relative to Difference    |    Lower is better',2,10.5)
    names = ['circle','sphere','torus','mobius','klein']
    x = np.arange(len(names))
    for ax,title,field in zip(axes,['Hard NRMSE','Seam direction gap, P95'],['hard','seam_c1_p95']):
        ax.axhline(1,lw=1,color=GRAY)
        ax.set_title(title,loc='left',color=DARK,size=11)
        ax.set_xticks(x,['Circle','Sphere','Torus','Möbius','Klein'])
        ax.set_xlim(-.45,4.45)
        for h,(arm,color) in enumerate(zip(['double','local','plane'],[GRAY,BLUE,RED])):
            def values(a):
                return np.array([mean(float(r[field]) for r in subset(geo,name=k,arm=a)) for k in names])
            shift = x+.19*(h-1)
            ratio = values(arm)/values('difference')
            ax.vlines(shift,1,ratio,lw=2,color=color)
            ax.scatter(shift,ratio,color=color,s=33,label=arm.title(),zorder=3)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',frameon=False,
               ncol=3,labelcolor=DARK,fontsize=9)
    save(fig,path/(PREFIX+'controls.png'))


def margin(path):
    samples = subset(get(path,'margin_split'),test_seed=451177,mode='diffusion')
    fig,axes = start('Lorenz   /   Additional charts for contracted pairs',
                     'Independent test 451177    |    Same reference pairs within each training run    |    3 models per training set')
    series(axes,['residual','axis','quarter'],samples,
           [lambda a:100*count(a,'forced_isolated')/count(a,'forced_original'),
            lambda a:100*count(a,'fail')/count(a,'switches'),
            lambda a:mean(float(r['hard']) for r in a)],
           ['Original pairs resolved (%)','Two-sided failures (%)','Hard NRMSE'])
    key(fig)
    save(fig,path/(PREFIX+'margin.png'))


def witness(path):
    data = subset(get(path,'witness'),confirmed=1)
    groups = {}
    for r in data:
        index = (r['test_seed'],r['expert'],r['first'],r['second'])
        groups.setdefault(index,{})[r['arm']] = max(float(r[k]) for k in ('left','right'))
    fig,axes = start('Lorenz   /   Replaying the original collisions',
                     'Training set 452002, seed 17    |    Larger of the two winner errors, normalized by R',2,10.6)
    for ax,t in zip(axes,['451174','451177']):
        batch = [g for i,g in groups.items() if i[0]==t]
        batch.sort(key=lambda g:g['residual'])
        ax.set_title(f'Test {t}   /   {len(batch)} pairs',loc='left',fontsize=11,color=DARK)
        x = np.arange(1,len(batch)+1)
        ax.vlines(x,[r['quarter'] for r in batch],[r['residual'] for r in batch],
                  lw=1,color='#cad5da')
        ax.axhline(.05,color=GRAY,ls='--',lw=1)
        for arm,col,marker in [('residual',RED,'o'),('axis',GRAY,'x'),('quarter',BLUE,'o')]:
            ax.scatter(x,[r[arm] for r in batch],s=21,color=col,marker=marker,label=arm.title(),zorder=3)
        ax.set_ylim(0,.07)
        ax.set_yticks([.0,.02,.04,.05,.06])
        ax.set_xticks(x[::2])
        ax.set_xlabel('Pair, ranked by Residual error',color=GRAY,size=9)
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=3,loc='lower center',frameon=False,fontsize=9)
    save(fig,path/(PREFIX+'witness.png'))


def soft(path):
    data = subset(get(path,'soft'),arm='quarter',test_seed=451177)
    fig,axes = start('Lorenz   /   How non-candidate weights affect Soft reconstruction',
                     'Quarter, fixed experts and original candidate sets    |    Nine paired networks on test 451177')
    for ax,k,title in zip(axes,['outer_weight','outside','soft'],
                          ['Mass outside candidate sets','Outside residual, RMS / R','Soft NRMSE']):
        ax.set_xticks([0,1,2],['Raw','Linear','Quadratic'])
        ax.set_title(title,loc='left',color=DARK,size=11)
        for d,c in zip(SETS,COLORS):
            for s in (11,17,23):
                batch = subset(data,data_seed=d,seed=s)
                y = [float(subset(batch,policy=p)[0][k]) for p in ('raw','linear','quadratic')]
                ax.plot([0,1,2],y,'o-',ms=4,lw=1.1,color=c,alpha=.78)
        if k!='soft':
            ax.set_yscale('log')
    key(fig)
    save(fig,path/(PREFIX+'weights.png'))


def calibrated(path):
    q = subset(get(path,'margin_samples'),arm='quarter')
    g = get(path,'soft_samples')
    v7 = get(path,'v7')
    fig,axes = start('Lorenz   /   Generation with the same Quarter charts',
                     'Soft W1    |    Each line follows one model across weight policies    |    Mean of 3 paired noise draws')
    for d,ax in zip(SETS,axes):
        ax.set_title('Training set '+d,loc='left',fontsize=11,color=DARK)
        ax.set_xticks(range(4),['Raw','Linear','Quadratic','Timed'],rotation=18,ha='right')
        ax.set_ylim(.06,.27)
        ax.set_yticks([.08,.12,.16,.20,.24])
        def avg(data):
            return mean(float(r['w1']) for r in subset(data,data_seed=d,mode='soft'))
        ax.axhline(avg(v7),color=GRAY,ls='--',lw=1.2,label='v7')
        for s,c in zip((11,17,23),COLORS):
            values = [avg(subset(q+g,seed=s,arm=a)) for a in ('quarter','linear','quadratic','timed')]
            ax.plot(values,'o-',ms=4,lw=1.4,color=c,label=f'Seed {s}')
    fig.legend(*axes[0].get_legend_handles_labels(),ncol=4,loc='lower center',frameon=False,fontsize=9)
    save(fig,path/(PREFIX+'generation.png'))


def plot(path=RESULT):
    pairing(path)
    switches(path)
    noise(path)
    controls(path)
    margin(path)
    witness(path)
    soft(path)
    calibrated(path)


if __name__=='__main__':
    plot()
