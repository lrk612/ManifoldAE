"""Show individual seeds and failure denominators for the inverse-map comparisons."""
import numpy as np
from plot_basin import axes,per_seed
from plot_island import BLUE,GRAY,GOLD,RED,GREEN,DARK,RESULT,save,subset,total,rows

MAIN = ('base','head','decoder','anchor','local','guard','retain','firm')
PILOT = ('base','anchor','retain','firm','jet','identity','teacher')
COLORS = dict(base=GRAY,head=GOLD,decoder='#835998',anchor=RED,
              local='#876034',guard='#3391b4',retain=GREEN,firm='#569c65',
              jet=BLUE,identity='#835998',teacher=GOLD)


def data(path,part,**kw):
    return subset(rows(path/f'slope_{part}.csv'),**kw)


def matrix(g,arms,key,n):
    groups = [{r['stem']:float(r[key]) for r in subset(g,update=arm)} for arm in arms]
    if not all(len(v)==n and v.keys()==groups[0].keys() for v in groups):
        raise ValueError(f'Unpaired {key}')
    return np.asarray([[v[s] for s in sorted(v)] for v in groups])


def paired(ax,g,arms,key,n,title):
    per_seed(ax,matrix(g,arms,key,n),arms,[COLORS[a] for a in arms])
    ax.set_title(title,color=DARK,size=11,pad=12,loc='left')


def fixed(path):
    fig,panels = axes('Lorenz   /   Which update changes the derivative?',
                    '9 diffusion runs     ·     Each line follows a model     ·     Dark marks show means',3,4.55)
    fig.subplots_adjust(bottom=.22,wspace=.27)
    g = data(path,'fixed',sides='all')
    paired(panels[0],g,MAIN,'velocity_gap_p95',9,'Fixed roots  ·  tangent gap P95')
    h = data(path,'flow',phase='diffusion',test_seed=451196)
    paired(panels[1],subset(h,grid=16),MAIN,'velocity_gap_p95',9,'New paths  ·  tangent gap P95')
    paired(panels[2],subset(h,grid=1),MAIN,'hard',9,'New paths  ·  Hard NRMSE')
    top = max(ax.get_ylim()[1] for ax in panels[:2])
    for ax in panels[:2]:
        ax.set_ylim(0,top)
    save(fig,path/'slope_fixed.png')


def opportunities(path):
    fig,panels = axes('Lorenz   /   A tie and a full frame step test different events',
                    'New paths (451196)     ·     9 diffusion runs pooled     ·     Labels give failures / opportunities',
                    2,4.95)
    fig.subplots_adjust(left=.095,bottom=.11,wspace=.24,top=.725)
    for ax,(grid,field,den,title) in zip(panels,[(16,'tie_fail','valid','At visible ties  ·  16× path'),
                                  (1,'fail','switches','At both endpoints  ·  native step')]):
        batch = data(path,'flow',phase='diffusion',grid=grid,test_seed=451196)
        vals = [subset(batch,update=a) for a in MAIN]
        counts = [(total(g,field),total(g,den)) for g in vals]
        x = [1000*a/b for a,b in counts]
        ax.barh(MAIN,x,color=[COLORS[k] for k in MAIN],height=.58)
        ax.invert_yaxis()
        ax.set_xlim(0,max(x)*1.48)
        ax.set_title(title,color=DARK,size=11,pad=10,loc='left')
        ax.set_xlabel('Failures per 1,000',color=GRAY,size=9)
        for i,(a,b) in enumerate(counts):
            ax.text(x[i]+max(x)*.028,i,f'{a} / {b:,}',va='center',color=DARK,size=9)
    save(fig,path/'slope_switch.png')


def pilot(path):
    fig,panels = axes('Lorenz   /   Derivative targets from training observations',
                    'Single training cloud     ·     3 diffusion runs     ·     451196 paths     ·     3 noise draws per model',
                    3,4.6)
    fig.subplots_adjust(bottom=.22,wspace=.27)
    h = data(path,'flow',phase='diffusion',test_seed=451196,data_seed=1)
    paired(panels[0],subset(h,grid=16),PILOT,'velocity_gap_p95',3,'Tangent gap P95')
    paired(panels[1],subset(h,grid=1),PILOT,'hard',3,'Hard NRMSE')
    samples = data(path,'generation',name='lorenz',data_seed=1)
    paired(panels[2],samples,PILOT,'hard_w1',3,'Hard generation distance')
    for ax,group,key in [(panels[2],samples,'hard_w1'),(panels[1],subset(h,grid=1),'hard')]:
        v = matrix(group,PILOT,key,3)
        lo,hi = v.min(),v.max()
        ax.set_ylim(lo-.15*(hi-lo),hi+.15*(hi-lo))
    save(fig,path/'slope_pilot.png')


def diffusion(path):
    # Pair training data, model seed, parent trial and final number of charts.
    fig,panels = axes('Lorenz   /   Matched chart counts with and without diffusion',
                      'New paths (451196)     ·     6 matched pairs     ·     Below the diagonal favors diffusion',
                      3,4.65)
    fig.subplots_adjust(bottom=.16,wspace=.39,left=.08)
    arms = ('base','anchor','firm')
    for ax,(grid,key,label) in zip(panels,[(16,'velocity_gap_p95','Tangent gap P95'),
                                 (16,'tie_side_p95','Larger side error P95'),(1,'hard','Hard NRMSE')]):
        g = data(path,'flow',test_seed=451196,grid=grid)
        def index(phase,u):
            return {tuple(r[k] for k in ('data_seed','seed','trial','k')):float(r[key])
                    for r in subset(g,phase=phase,update=u)}
        ax.set_title(label,color=DARK,size=11,pad=10,loc='left')
        for arm,marker in zip(arms,('o','^','s')):
            x,y = index('clean',arm),index('diffusion',arm)
            paired_ids = sorted(set(x)&set(y))
            if len(paired_ids)!=6:
                raise ValueError('Changed capacity control')
            ax.scatter([x[k] for k in paired_ids],[y[k] for k in paired_ids],color=COLORS[arm],
                       label=arm,marker=marker,s=36,edgecolors='white',lw=.7,zorder=3)
        top = max(ax.get_xlim()[1],ax.get_ylim()[1])
        ax.plot([0,top],[0,top],ls='--',color=GRAY,lw=1.1)
        ax.set(xlim=(0,top),ylim=(0,top),xlabel='Clean',ylabel='Diffusion')
    panels[0].legend(fontsize=8,frameon=False,loc='upper left',borderaxespad=.2)
    save(fig,path/'slope_diffusion.png')


def offsets(path):
    fig,panels = axes('Lorenz   /   How far does a boundary move?',
                      'Strong secant penalty     ·     Constant offsets of length 0.01     ·     Lines join equal-capacity pairs',
                      3,4.75)
    fig.subplots_adjust(bottom=.19,wspace=.3)
    g = data(path,'bias',update='firm')
    noise = ('outside','inside','full')
    def key(r):
        return tuple(r[k] for k in ('data_seed','seed','trial','k'))
    for ax,(label,value) in zip(panels,[
            ('Route changes per 1,000 points',lambda r:1000*int(r['changed'])/int(r['n'])),
            ('Matched time shift P95  ·  frames',lambda r:float(r['p95'])),
            ('Lost + added per 1,000 clean ties',lambda r:1000*(int(r['lost'])+int(r['added']))/
              (int(r['matched'])+int(r['lost']))) ]):
        for i,kind in enumerate(noise):
            aa,bb = [{key(r):value(r) for r in subset(g,noise=kind,phase=p)}
                     for p in ('clean','diffusion')]
            ids = sorted(set(aa)&set(bb))
            if len(ids)!=6:
                raise ValueError('Wrong matched offset cohort')
            x = [i-.15,i+.15]
            y = np.array([[aa[k],bb[k]] for k in ids])
            ax.plot(x,y.T,color='#a9bbc3',lw=1.,alpha=.8,zorder=1)
            for j,(c,mode) in enumerate([(GRAY,'Clean'),(BLUE,'Diffusion')]):
                ax.scatter([x[j]]*len(ids),y[:,j],s=24,color=c,alpha=.75,edgecolors='white',
                           lw=.5,label=mode if not i else None,zorder=2)
                ax.plot([x[j]-.09,x[j]+.09],[y[:,j].mean()]*2,color=DARK,lw=2.1,zorder=3)
        ax.set_xticks(range(3),['Outside 3D','Within 3D','Full 64D'])
        ax.set_title(label,loc='left',color=DARK,size=10,pad=12)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-.4,2.4)
    fig.legend(*panels[0].get_legend_handles_labels(),loc='lower center',
               ncol=2,frameon=False,bbox_to_anchor=(.51,.006),fontsize=9)
    save(fig,path/'slope_bias.png')


def example(path):
    source = max(data(path,'examples',update='firm'),key=lambda v:float(v['distance']))
    keep = {k:source[k] for k in ('stem','first','second','expert')}
    trace = data(path,'lines',**keep)
    fig,panels = axes('Lorenz   /   Two distinct states share one expert coordinate',
                      f"Cloud {source['data_seed']}     ·     Seed {source['seed']}     ·     Expert {source['expert']}"
                      f"     ·     Observation distance {float(source['distance']):.5f}"
                      f"     ·     Coordinate distance {float(source['gap']):.2e}",3,4.65)
    fig.subplots_adjust(left=.08,bottom=.15,wspace=.32)
    for ax,(key,title) in zip(panels,[('x','Observed states'),('z','Learned 2D coordinates'),
                                     ('y','Decoded states')]):
        ax.set_title(title,color=DARK,size=11,pad=11,loc='left')
        for i,c in enumerate((BLUE,RED)):
            branch = sorted(subset(trace,branch=i),key=lambda v:int(v['index']))
            xy = np.array([[float(r[key+f]) for f in '12'] for r in branch])
            owner = np.array([v['owner']==source['expert'] for v in branch])
            ax.plot(*xy.T,lw=1,ls=':',color=c)
            ax.plot(*np.where(owner[:,None],xy,np.nan).T,lw=2.2,color=c)
            ax.scatter(*xy[len(xy)//2],s=94 if i==0 else 24,edgecolors=c,
                       facecolors='white' if not i else c,lw=1.9,zorder=4+i)
        ax.set_aspect('equal',adjustable='datalim')
        ax.ticklabel_format(style='plain',useOffset=False)
        ax.margins(.18)
        ax.set_xlabel('Physical plane  /  R' if key!='z' else 'Expert coordinates',color=GRAY,size=9)
    # Identical scale and centering for both views of the physical plane.
    limits = np.vstack([ax.dataLim.get_points() for ax in panels[::2]])
    half = np.abs(limits).max()*1.24
    for ax in panels[::2]:
        ax.set_aspect('equal',adjustable='box')
        ax.set(xlim=(-half,half),ylim=(-half,half))
    save(fig,path/'slope_example.png')


def main(path=RESULT):
    fixed(path)
    opportunities(path)
    pilot(path)
    diffusion(path)
    offsets(path)
    example(path)


if __name__=='__main__':
    main()
