"""Pair fixed collision screens with component counts and held-out switch locations."""
from statistics import mean
import numpy as np

from plot_basin import axes
from plot_island import avg,BLUE,RED,GREEN,GRAY,DARK,GOLD,RESULT,rows,save,subset,total


ORDER = ('metric','gain','tilt','relative','graph','wide','full')
PAL = [GRAY,'#9a77ab','#67538c',GOLD,'#5895b3',GREEN,BLUE]


def select(path,part,**kw):
    return subset(rows(path/f'weave_{part}.csv'),**kw)


def collisions(path):
    fig,ax = axes('Lorenz   /   All seven gates face the same intervals',
                   '9 diffusion models    ·    Separation above 0.05 R    ·    Labels show large contacts / all contacts',
                   3,4.9)
    fig.subplots_adjust(left=.108,right=.965,wspace=.45,bottom=.14,top=.72)
    for a,zone,title in zip(ax,('A','U'),('Top1 regions','Candidate regions')):
        data = select(path,'union',domain=zone,phase='diffusion')
        group = [subset(data,policy=p) for p in ORDER]
        if not all(len(v)==9 for v in group):
            raise ValueError(zone)
        counts = [(total(g,'over05'),total(g,'union')) for g in group]
        rates = [100*x/n for x,n in counts]
        a.barh(ORDER,rates,height=.58,color=PAL)
        a.invert_yaxis()
        a.set_xlim(0,1.76*max(rates))
        for i,(x,n) in enumerate(counts):
            a.text(rates[i]+.03*max(rates),i,f'{x} / {n:,}',va='center',size=8.8,color=DARK)
        a.set_xlabel('Large contacts (%)',size=9,color=GRAY)
        a.set_title(title,pad=10,loc='left',size=11,color=DARK)
    a = ax[2]
    data = select(path,'study',name='lorenz',phase='diffusion')
    over = [total(subset(data,policy=p),'after_double_ok') for p in ORDER]
    base = over[0]
    a.axvline(0,color=GRAY,lw=1)
    a.barh(ORDER,[(x-base)/base*100 for x in over],height=.58,color=PAL)
    a.invert_yaxis()
    a.set_xlim(-10,9)
    for i,x in enumerate(over):
        a.text((x-base)/base*100+(.55 if x>=base else -.55),i,f'{x:,}',ha='left' if x>=base else 'right',
               size=9,color=DARK,va='center')
    a.set_xlabel('Change from metric (%)',size=9,color=GRAY)
    a.set_title('Frames with two valid charts',pad=10,loc='left',size=11,color=DARK)
    save(fig,path/'weave_contacts.png')


def remaining(path):
    fixed = select(path,'alternatives',shared=1,phase='diffusion')
    fixed.sort(key=lambda r:float(r['need']))
    diff = select(path,'failures',phase='diffusion')
    fig,ax = axes('Lorenz   /   Where routing still fails',
                  'Left and center   ·   remaining shared contacts on 451198       /       Right   ·   failures on two sets of held-out paths',
                  3,4.65)
    fig.subplots_adjust(wspace=.38,left=.072,right=.97)
    i = np.arange(1,len(fixed)+1)
    for a,(u,v),title,ticks in zip(ax,[('selected','best'),('need','alpha')],
            ['Worst endpoint error','Smooth penalty coefficient'],[('Top1','Best distinct'),('Needed','Fitted')]):
        hi,lo = [[float(r[f]) for r in fixed] for f in (u,v)]
        a.vlines(i,lo,hi,lw=1.25,color='#a4b5be')
        a.scatter(i,hi,c=RED,s=19,zorder=3,label=ticks[0])
        a.scatter(i,lo,c=GREEN,s=19,zorder=3,label=ticks[1])
        a.set_xlabel('Shared contact, sorted by required coefficient',color=GRAY,size=8)
        a.set_title(title,color=DARK,size=11,pad=10,loc='left')
        a.set_xticks([1,5,10,15])
        if u=='selected':
            a.axhline(.025,c=GRAY,lw=1,ls='--')
            a.set_ylim(.015,.041)
        else:
            a.set_yscale('log')
            a.set_yticks((4,8,16,32,64),('4','8','16','32','64'))
            a.set_ylim(3.4,85)
        a.legend(frameon=False,fontsize=8,loc='upper left',ncol=1)
    a = ax[2]
    a.set_title('Best available expert',color=DARK,size=11,pad=10,loc='left')
    for grid,l,c in [(16,'451199   /   16×',BLUE),(1,'451198   /   1×',RED)]:
        g = subset(diff,grid=grid)
        a.scatter([100*float(r['rank']) for r in g],[float(r['best']) for r in g],
                  c=c,s=20,alpha=.8,label=l)
    a.set_ylim(bottom=.044)
    a.set_xlim(94.5,100.3)
    a.axhline(.05,color=GRAY,ls='--',lw=1)
    a.set_xlabel('Nearest training distance (percentile)',color=GRAY,size=8.7)
    a.legend(frameon=False,fontsize=8,loc='upper left')
    save(fig,path/'weave_remaining.png')


def offsets(path):
    data = select(path,'bias',matched_k=1,policy='wide')
    fig,axes0 = axes('Lorenz   /   Matched capacity under sensor bias',
                '6 model pairs    ·    Each line joins the same training cloud and seed    ·    Mean of two offsets per fit',
                3,4.55)
    fig.subplots_adjust(wspace=.35,left=.075,bottom=.15,right=.975)
    for a,noise,title in zip(axes0,['outside','inside','full'],
                          ['Orthogonal to observed subspace','Within observed subspace','Unrestricted 64D bias']):
        batch = subset(data,noise=noise)
        xy = []
        for u,v in sorted({(r['data_seed'],r['seed']) for r in batch}):
            matched = subset(batch,data_seed=u,seed=v)
            values = [avg(subset(matched,phase=p),'p95') for p in ('clean','diffusion')]
            xy.append(values)
            a.plot([0,1],values,color=GREEN if values[1]<values[0] else RED,marker='o',ms=4,alpha=.72,lw=1)
        if len(xy)!=6 or len(batch)!=24:
            raise ValueError(noise)
        for j,values in enumerate(zip(*xy)):
            a.plot([j-.105,j+.105],[mean(values)]*2,lw=2.4,c=DARK)
        a.set_xlim(-.23,1.23)
        a.set_ylim(bottom=0)
        a.set_xticks([0,1],['Clean','Diffusion'])
        a.set_title(title,color=DARK,size=10.5,pad=9,loc='left')
    axes0[0].set_ylabel('Switch displacement P95 (frames)',size=9,color=GRAY)
    save(fig,path/'weave_offsets.png')


def main(path=RESULT):
    collisions(path)
    remaining(path)
    offsets(path)


if __name__=='__main__':
    main()
