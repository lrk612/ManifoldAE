"""Figures for the held-out graph, reconstruction and chart checks."""
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from plot_join import BLUE,RED,DARK,GRAY,RESULT,save,decor
from report import rows
from sector_report import subset

GREEN = '#087a68'
GOLD = '#d1951a'
COLORS = [GRAY,'#795e90',RED,BLUE]
NAMES = ('Quarter','Continue','Axis','Island')
ARMS = ('quarter','continue','axis','island')


def select(path,source,**kwargs):
    return subset(rows(path/f'island_{source}.csv'),**kwargs)


def total(g,k):
    return sum(int(r[k]) for r in g)


def avg(g,k):
    return mean(float(r[k]) for r in g)


def header(fig,title,detail):
    fig.text(.045,.96,title,size=16,color=DARK,weight='bold',va='top')
    fig.text(.045,.878,detail,size=10,color=GRAY,va='top')


def diagnosis(path):
    g = select(path,'scan',mode='diffusion',arm='quarter',domain='candidate')
    fig,axes = plt.subplots(1,2,figsize=(10.5,4.35))
    fig.subplots_adjust(left=.09,right=.975,bottom=.15,top=.73,wspace=.29)
    header(fig,'Which graph breaks survive a denser sample?',
           'Lorenz   /   91 charts   /   6,088 original candidate memberships outside the largest 8-NN component')
    for ax in axes:
        decor(ax)
    for cohort,label,color in [('original','20,000 points',BLUE),('pooled','60,000 points',RED)]:
        groups = [subset(g,cohort=cohort,k=k) for k in (4,8,16,32)]
        for ax,values in zip(axes,([sum(int(r['components'])>1 for r in v) for v in groups],
                                    [total(v,'outside')-total(v,'joined') for v in groups])):
            ax.plot(range(4),values,'o-',color=color,lw=2,ms=6,label=label)
            ax.set_xticks(range(4),[4,8,16,32])
            ax.set_xlabel('Neighbors per point')
    axes[0].set_ylim(0,96)
    axes[1].set_ylim(0,6600)
    axes[0].set_title('Disconnected candidate charts',loc='left',pad=11)
    axes[1].set_title('Original memberships still apart',loc='left',pad=11)
    axes[0].legend(frameon=False)
    save(fig,path/'island_density.png')


def example(path):
    points = select(path,'example')
    x,z = [np.array([float(r[k]) for r in points]) for k in ('x','z')]
    fig,axes = plt.subplots(1,3,figsize=(11.5,4.45),sharex=True,sharey=True)
    fig.subplots_adjust(left=.07,right=.98,bottom=.19,top=.71,wspace=.09)
    header(fig,'Two parts of the same candidate chart',
           'Lorenz   /   train 452001   /   seed 17   /   chart 5   /   same 3,185 held-out points in every view')
    for ax,key,title in zip(axes,('component','axis','island'),
                            ('Original graph components','PCA split','Connected-component split')):
        decor(ax)
        labels = np.array([int(r[key]) for r in points])
        if key=='component':
            labels = np.minimum(labels,1)
        for j,color in enumerate((BLUE,RED,GOLD)):
            take = labels==j
            ax.scatter(x[take],z[take],color=color,s=5,edgecolor='none',alpha=.72)
        arm = key if key!='component' else 'quarter'
        bad = np.array([r[arm+'_ok']=='0' for r in points])
        if bad.any():
            ax.scatter(x[bad],z[bad],s=16,lw=.85,color=DARK,marker='x',zorder=4)
        ax.set_title(title,loc='left',fontsize=11,pad=11,color=DARK)
        ax.set_xlabel('x')
    axes[0].set_ylabel('z')
    fig.text(.07,.025,'Blue and orange mark the two groups within each view. Gold marks joint candidates. '
             'Crosses mark errors above 0.05 R.',color=GRAY,fontsize=9)
    save(fig,path/'island_example.png')


def lorenz(path):
    scores = select(path,'split',test_seed=451178,mode='diffusion')
    charts = select(path,'charts',test_seed=451178,mode='diffusion')
    rec = select(path,'reconstruction',mode='diffusion',policy='timed')
    draws = select(path,'samples',mode='soft')
    part = select(path,'follow',mode='diffusion',test_seed=451178)
    fig,axes = plt.subplots(2,3,figsize=(11.5,6.4))
    fig.subplots_adjust(left=.075,right=.985,top=.775,bottom=.08,wspace=.27,hspace=.52)
    header(fig,'Does a better partition also improve the maps?',
           'Lorenz   /   9 diffusion models   /   180,000 held-out frame evaluations   /   lower is better')
    values = []
    for arm in ARMS:
        c,s = subset(charts,arm=arm),subset(scores,arm=arm)
        p = subset(part,arm='quarter' if arm=='continue' else arm)
        values.append([total(c,'points')-total(c,'largest'),
                       100*(1-total(p,'accurate')/total(p,'pairs')),total(s,'top')+total(s,'top_recovered'),
                       100*total(s,'fail')/total(s,'switches'),
                       1000*avg(subset(rec,arm=arm),'hard'),avg(subset(draws,arm=arm),'w1')])
    titles = ('Outside main component','Unresolved old pairs (%)','Top1 crossings',
              'Failed handoffs (%)','Hard NRMSE  ×  1,000','Soft generation W1')
    for ax,vals,title in zip(axes.flat,np.array(values).T,titles):
        decor(ax)
        ax.bar(range(4),vals,color=COLORS,width=.66)
        for j,v in enumerate(vals):
            label = f'{v:,.0f}' if title in (titles[0],titles[2]) else f'{v:.4f}' if v<1 else f'{v:.2f}'
            ax.text(j,v+max(vals)*.035,label,ha='center',fontsize=9,color=DARK)
        ax.set_title(title,loc='left',pad=9,color=DARK,fontsize=11)
        ax.set_xticks(range(4),NAMES,fontsize=8)
        ax.set_ylim(0,1.22*max(vals))
    save(fig,path/'island_lorenz.png')

def surfaces(path):
    fig,axes = plt.subplots(2,3,figsize=(11.6,6.6))
    fig.subplots_adjust(left=.09,right=.98,top=.77,bottom=.1,wspace=.29,hspace=.5)
    header(fig,'Repairing a partition versus starting with eight charts',
           'Diffusion   /   three matched seeds   /   circles show runs, lines connect averages')
    methods = ['K4','Quarter','Axis','Island','K8']
    for i,name in enumerate(('klein','torus')):
        seq = [('surface','difference'),('surface','quarter'),('transfer','axis'),
               ('transfer','island'),('restart','restart')]
        for j,(label,file,metric) in enumerate([('Hard NRMSE','reconstruction','hard'),
                                                 ('Soft W1','samples','w1'),
                                                 ('Hard W1','samples','w1')]):
            ax = axes[i,j]
            decor(ax)
            series = []
            for stage,arm in seq:
                g = select(path,stage+'_'+file,name=name,arm=arm,policy='timed')
                if not j:
                    g = [r for r in g if r.get('mode','diffusion')=='diffusion'
                         and r.get('sample_set','scan')=='scan']
                else:
                    g = subset(g,mode='soft' if j==1 else 'hard')
                series.append([avg(subset(g,seed=s),metric) for s in (11,17,23)])
            v = np.array(series)
            ax.plot(np.arange(5),v.mean(1),lw=1.7,color=DARK,zorder=2)
            for x,(y,color) in enumerate(zip(v,[GRAY,'#795e90',RED,BLUE,GREEN])):
                ax.scatter(x+np.linspace(-.08,.08,3),y,s=26,color=color,zorder=3,alpha=.88)
            ax.set_title(label,loc='left',color=DARK,pad=8,fontsize=11)
            ax.set_xticks(range(5),methods,fontsize=8)
            if not j:
                ax.set_ylabel(name.capitalize(),fontsize=12,color=DARK,weight='bold')
            if name=='torus' and j:
                ax.set_yscale('log')
            else:
                ax.set_ylim(bottom=0)
    save(fig,path/'island_surfaces.png')


def seams(path):
    g = select(path,'split',mode='diffusion',test_seed=451178)
    ids = sorted({(int(r['data_seed']),int(r['seed'])) for r in g})
    fig,axes = plt.subplots(1,3,figsize=(11.7,4.6),sharey=True)
    fig.subplots_adjust(left=.13,right=.975,bottom=.2,top=.75,wspace=.16)
    header(fig,'Handoff failures and directional gaps by model',
           'Lorenz   /   held-out trajectories   /   training data and model seed at left')
    for ax,field,title in zip(axes,('parent_fail','c1_p95','c1_max'),
                              ('Original handoffs that fail','Directional gap  /  P95','Directional gap  /  max')):
        decor(ax)
        for i,(d,s) in enumerate(ids):
            t = subset(g,data_seed=d,seed=s)
            v = [float(subset(t,arm=a)[0][field]) for a in ('quarter','axis','island')]
            ax.plot([min(v),max(v)],[i,i],color='#b5c2cd',lw=1.4)
            for n,(val,c,m) in enumerate(zip(v,(GRAY,RED,BLUE),('s','^','o'))):
                ax.scatter(val,i+.10*(n-1),s=33,c=c,marker=m,zorder=4,edgecolor='white',lw=.45)
        ax.set_yticks(range(len(ids)),[f'{d}  /  {s}' for d,s in ids])
        ax.set_title(title,loc='left',fontsize=11,color=DARK,pad=10)
        if field=='c1_max':
            ax.set_xscale('log')
            ax.set_xticks([.5,1,2,5,10,20],['0.5','1','2','5','10','20'])
    axes[0].set_xlim(left=0)
    axes[0].invert_yaxis()
    legend = [Line2D([],[],color=c,lw=0,marker=m,label=a) for a,c,m in
              zip(('Quarter','Axis','Island'),(GRAY,RED,BLUE),('s','^','o'))]
    fig.legend(handles=legend,loc='lower center',ncol=3,frameon=False,bbox_to_anchor=(.5,.02))
    save(fig,path/'island_seams.png')


def collision(path):
    points = select(path,'klein_case')
    x = np.array([[float(r[k]) for k in ('u','v','a','b','margin','error')] for r in points])
    # Move the parametric seam away from this region. Advancing u by a full
    # period on the Klein bottle also reverses v. Use that same color at right.
    seam = x[:,0]<.25
    x[seam,0] += 1
    x[seam,1] *= -1
    x[:,1] = (x[:,1]-.48)%1+.48
    roots = x[:2]
    mesh = x[2:]
    mesh = mesh[mesh[:,4]>0.]
    fig,axes = plt.subplots(1,2,figsize=(10.3,4.8))
    fig.subplots_adjust(left=.09,right=.90,top=.74,bottom=.18,wspace=.27)
    header(fig,'Two distant states share a coordinate',
           'Klein   /   Island   /   seed 17   /   chart 3   /   both points are strict winners')
    for i,(ax,title) in enumerate(zip(axes,('Surface parameters','Learned coordinates'))):
        decor(ax)
        j = 2*i
        ax.set_title(title,loc='left',color=DARK,fontsize=11,pad=9)
        sc = ax.scatter(*mesh[:,j:j+2].T,c=mesh[:,1],s=6,cmap='viridis',vmin=.48,vmax=1.48,lw=0)
        for p,c,marker,sz in zip(roots,[RED,DARK],['o','x'],[158,65]):
            opts = dict(facecolors='none',edgecolors=c) if marker=='o' else dict(color=c)
            ax.scatter(p[j],p[j+1],s=sz,marker=marker,lw=1.9,zorder=6,**opts)
        ax.set_xlabel('u' if i==0 else 'z1')
        ax.set_ylabel('v' if i==0 else 'z2')
    bar = fig.colorbar(sc,cax=fig.add_axes([.921,.18,.013,.56]))
    bar.ax.set_title('v',color=GRAY,pad=9)
    fig.text(.08,.025,'Observation distance  0.876 R      /      Coordinate gap  1.13e−14      /      '
             'Reconstruction errors  0.031 R and 0.883 R',color=GRAY,size=9)
    save(fig,path/'island_collision.png')


def trace(path):
    data = select(path,'trace',mode='soft')
    fig,axes = plt.subplots(1,2,figsize=(10.6,4.45),sharey=True)
    fig.subplots_adjust(left=.09,right=.98,bottom=.18,top=.73,wspace=.13)
    header(fig,'When do the outliers appear?',
           'Torus   /   seed 23   /   5,000 identical initial samples   /   draw 20261129   /   Soft')
    for ax,clock,title in zip(axes,('trained','late'),('Original switch time','Diagnostic switch at 0.90')):
        decor(ax)
        for key,label,color in [('difference','K4',GRAY),('quarter','Quarter',RED),
                                ('island','Island',BLUE),('restart','K8',GREEN)]:
            g = subset(data,arm=key,clock=clock)
            ax.plot([float(r['time']) for r in g],[float(r['max_prediction']) for r in g],
                    lw=1.8,label=label,color=color)
        ax.set_yscale('log')
        ax.set_title(title,fontsize=11,color=DARK,loc='left')
        ax.set_xlim(.63,1.)
        ax.set_xlabel('Denoising time')
    axes[0].set_ylabel('Maximum prediction norm')
    axes[0].legend(loc='upper left',frameon=False)
    save(fig,path/'island_instability.png')


if __name__=='__main__':
    for plot in (diagnosis,example,lorenz,surfaces,seams,collision,trace):
        plot(RESULT)
