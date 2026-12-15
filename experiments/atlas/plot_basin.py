"""Paired neural chart diagnostics on the same held-out samples."""
from statistics import mean
import matplotlib.pyplot as plt
import numpy as np
from plot_join import BLUE,RED,DARK,GRAY,RESULT,save,decor
from plot_island import header,total,avg,GREEN,GOLD
from sector_report import subset
from report import rows

ORDER = ('first','stress','local','probe','refined')
LABELS = ('First','Stress','Local','Feature','Stress + splits')
COLORS = (GRAY,BLUE,GOLD,'#7457a1',GREEN)
SHAPES = ('circle','sphere','mobius','torus','klein')
TITLES = ('Circle','Sphere','Möbius','Torus','Klein')


def data(path,part,**opts):
    return subset(rows(path/f'basin_{part}.csv'),**opts)


def axes(title,subtitle,n=3,height=4.4):
    fig,ax = plt.subplots(1,n,figsize=(11.7,height))
    fig.subplots_adjust(left=.08,right=.975,bottom=.20,top=.73,wspace=.35)
    header(fig,title,subtitle)
    for a in ax:
        decor(a)
    return fig,ax


def per_seed(ax,values,labels,colors):
    x = np.arange(len(labels))
    for sample in np.array(values).T:
        ax.plot(x,sample,color='#80959f',alpha=.39,lw=.85,zorder=1)
    for i,(v,col) in enumerate(zip(values,colors)):
        ax.scatter([i]*len(v),v,s=20,facecolor=col,alpha=.6,edgecolors='white',lw=.35,zorder=2)
        ax.plot([i-.18,i+.18],[mean(v)]*2,color=DARK,lw=2.25,zorder=3)
    ax.set_xticks(x,labels,rotation=25,ha='right')
    ax.set_ylim(bottom=0)


def flow(path):
    g = data(path,'flow',phase='diffusion')
    fig,ax = axes('How much does the first partition matter?',
                  'Lorenz   /   K = 8, d = 2   /   9 matched networks   /   each line follows one fit, black bars show means')
    for a,(title,fn) in zip(ax,[
        ('Hard reconstruction NRMSE',lambda r:float(r['hard'])),
        ('Top1 contacts beyond 0.10 R',lambda r:int(r['top_over10'])),
        ('Failed handoffs (%)',lambda r:100*int(r['fail'])/int(r['switches']))]):
        values = [[fn(r) for r in subset(g,arm=b)] for b in ORDER[:4]]
        per_seed(a,values,LABELS[:4],COLORS[:4])
        a.set_title(title,loc='left',pad=10)
    save(fig,path/'basin_flow.png')


def directions(path):
    g = data(path,'normal',arm='stress')
    fig,ax = axes('Which directions does the encoder suppress?',
                  '5 analytic manifolds   /   fixed initial covers   /   each point averages 3 seeds   /   lower values indicate less gain or error')
    x = np.arange(len(SHAPES))
    for a,(key,title) in zip(ax,[('h_w_ratio','Outside the observation span'),
                                 ('h_n_ratio','Within-span normal gain'),
                                 ('hard_t_error','Tangent reconstruction error')]):
        a.set_title(title,loc='left',pad=10)
        pairs = np.array([[avg(subset(g,name=n,phase=m),key) for n in SHAPES] for m in ('clean','diffusion')])
        a.vlines(x,pairs.min(0),pairs.max(0),colors='#b3c1ce',lw=2)
        for y,c,label,marker in zip(pairs,(RED,BLUE),('Clean AE','Diffusion'),('s','o')):
            a.scatter(x,y,c=c,s=44,label=label,edgecolor='white',lw=.6,marker=marker,zorder=3)
        a.set_xticks(x,TITLES,rotation=26,ha='right')
        a.set_xlim(-.45,4.45)
        a.set_ylim(0,pairs.max()*1.15)
        a.set_ylabel('RMS error' if key=='hard_t_error' else 'Gain relative to tangent')
    ax[1].axhline(1.,lw=.85,linestyle='--',color=GRAY)
    ax[0].legend(frameon=True,facecolor='white',framealpha=1.,edgecolor='none',
                 ncol=2,loc='center',fontsize=8)
    save(fig,path/'basin_normal.png')


def switches(path):
    g = data(path,'intervals',phase='diffusion',left='first',right='stress')
    fig,ax = axes('Comparing failures on the same time intervals',
                  'Lorenz   /   First and Stress   /   fixed trajectory pairs   /   each bar counts intervals where either endpoint fails',2)
    names = ('Both switch','First only','Stress only','Neither')
    q = ('both','left','right','neither')
    x = np.arange(4)
    samples = [total(subset(g,scope=s,arm='first'),'intervals') for s in q]
    for a,percent in zip(ax,[False,True]):
        a.set_title('Failure rate (%)' if percent else 'Failures',loc='left',pad=10)
        for j,(arm,c) in enumerate(zip(ORDER[:2],COLORS[:2])):
            fail = np.array([total(subset(g,scope=s,arm=arm),'failed') for s in q])
            y = 100*fail/samples if percent else fail
            bars = a.bar(x+.36*(j-.5),y,.34,color=c,label=LABELS[j])
            a.bar_label(bars,fmt='%.1f' if percent else '%.0f',fontsize=8,padding=3,color=DARK)
        a.set_xticks(x,[f'{n}\n{v:,}' for n,v in zip(names,samples)])
        a.set_ylim(0,a.get_ylim()[1]*1.16)
        a.grid(axis='x',visible=False)
    ax[0].legend(loc='upper left',ncol=2,frameon=False)
    save(fig,path/'basin_intervals.png')


def contact(path):
    g = data(path,'trace',name='klein',phase='diffusion',seed=11,trial=3,expert=4)
    if len(g)!=579:
        raise ValueError('Expected three 193-point arcs')
    fig,ax = axes('A fold inside the winning region of one expert',
                  'Klein   /   seed 11   /   diagnostic cover, expert 4   /   A and B are distinct inputs with the same original code')
    for a,title in zip(ax,('Top1 logit margin','Signed chart determinant','Decoded position along AB')):
        a.set_title(title,loc='left',pad=11)
        a.axhline(0,lw=.85,ls='--',color=GRAY)
        a.set_xticks([0.,.5,1.],['A','Midpoint','B'])
        for u in (0.,1.):
            a.axvline(u,color='#9aaab4',lw=.85,ls=':')
    for arm,c,label in [('source',RED,'Original'),('tangent',BLUE,'Mean'),('tail',GREEN,'Tail')]:
        part = subset(g,arm=arm)
        def col(k):
            return np.array([float(r[k]) for r in part])
        x = col('fraction')
        if arm=='source':
            ax[0].plot(x,col('margin'),lw=2.2,c=DARK,label='Same gate')
            ax[2].plot(x,col('target'),ls='--',lw=1.3,c=GRAY,label='Target')
        for a,k in zip(ax[1:],['determinant','decoded']):
            a.plot(x,col(k),lw=2,c=c,label=label)
            a.scatter(x[[32,160]],col(k)[[32,160]],c=c,s=29,zorder=4,edgecolor='white',lw=.4)
    ax[1].legend(frameon=False,fontsize=8,loc='best')
    fig.text(.08,.04,'A and B set the scale of the last panel. The dashed line follows the input arc between the two points.',size=9,color=GRAY)
    save(fig,path/'basin_trace.png')


def alternatives(path):
    g = data(path,'case',arm='refined')
    fig,ax = axes('Accurate alternatives outside the gate',
                  'Lorenz   /   training group 452001, seed 23   /   one confirmed crossing   /   labels identify experts',2)
    for j,a in enumerate(ax):
        part = subset(g,side=j)
        x = np.array([float(r['gap']) for r in part])
        y = np.array([float(r['error']) for r in part])
        a.set_title(('Point A','Point B')[j],loc='left',pad=9)
        a.set_xscale('symlog',linthresh=1.)
        a.set_yscale('log')
        a.set_xlim(-.1,34.)
        a.set_ylim(.013,1.75)
        a.set_yticks([.02,.05,.1,.25,.5,1.],['.02','.05','.10','.25','.50','1'])
        a.set_xticks([0,.5,1,2,5,10,25],['0','0.5','1','2','5','10','25'])
        a.minorticks_off()
        a.axvspan(-.1,.5,color='#deecf5',zorder=0)
        a.axhspan(.013,.05,color='#e2f4ed',alpha=.82,zorder=0)
        a.axvline(.5,color=BLUE,ls='--',lw=.85)
        a.axhline(.05,color=GREEN,ls='--',lw=.85)
        for p,q,r in zip(x,y,part):
            color = RED if p==0 else GREEN if q<=.05 else GRAY
            a.scatter(p,q,c=color,s=58 if p==0 or q<=.05 else 23,
                      marker='D' if p==0 else 'o',edgecolor='white',lw=.7,zorder=3)
            if p==0 or q<=.05:
                a.annotate('Expert '+r['chart'],(p,q),xytext=(6,5 if p==0 else -10),
                           textcoords='offset points',color=color,size=9,weight='bold')
        a.text(.035,.91,'Candidate',color=BLUE,size=9,transform=a.transAxes)
        a.set_xlabel('Logit gap to the winner')
        a.set_ylabel('Reconstruction error / R')
    save(fig,path/'basin_case.png')


def tangent_panel(path):
    fields = [('reconstruction','hard','Hard NRMSE'),('normal','hard_t_error','Tangent derivative error'),
              ('geometry','seam_c1_p95','Seam derivative gap, P95')]
    fig,ax = axes('Does training the local inverse help on a fixed partition?',
                  'Diffusion   /   15 paired fits   /   same gate and update count   /   a ratio below one favors tangent training')
    for a,(source,k,title) in zip(ax,fields):
        opts = {'policy':'timed'} if source=='reconstruction' else {}
        old = data(path,source,arm='stress',phase='diffusion',**opts)
        new = data(path,'tangent_'+source,cohort='paired',phase='diffusion',**opts)
        a.set_title(title,loc='left',pad=10)
        a.axhline(1,c=GRAY,lw=1.1,ls='--')
        for i,n in enumerate(SHAPES):
            v,w = [sorted(subset(g,name=n),key=lambda r:r['seed']) for g in (old,new)]
            if len(v)!=3 or len(w)!=3:
                raise ValueError((n,k))
            y = [float(t[k])/float(s[k]) for s,t in zip(v,w)]
            a.scatter(i+np.linspace(-.09,.09,len(y)),y,c=[BLUE if u<1 else RED for u in y],
                      s=34,edgecolor='white',lw=.5,zorder=3)
            a.plot([i-.17,i+.17],[mean(y)]*2,lw=1.9,c=DARK)
        a.set_xticks(range(len(SHAPES)),TITLES,rotation=26,ha='right')
        a.set_ylim(bottom=0)
        a.set_ylabel('Tangent loss / original')
    save(fig,path/'basin_tangent.png')


if __name__=='__main__':
    for draw in (flow,directions,switches,contact,tangent_panel,alternatives):
        draw(RESULT)
