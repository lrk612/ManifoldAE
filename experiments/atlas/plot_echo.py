"""Observed handoffs, local coordinates and unconditional samples on held-out data."""
import numpy as np
import matplotlib.pyplot as plt
from plot_basin import axes,per_seed,SHAPES,TITLES
from plot_island import total,GREEN,GOLD,GRAY,DARK,BLUE,RED,RESULT,save,rows,subset


def data(path,part,**opts):
    return subset(rows(path/f'echo_{part}.csv'),**opts)


def handoffs(path):
    g = data(path,'holdout',arm='metric',mode='diffusion',test_seed='451190')
    fig,ax = axes('Fewer failed handoffs on new Lorenz trajectories',
                  '9 paired networks   /   10 new paths of 2,000 frames shared across fits   /   black bars show model means')
    for a,(key,title) in zip(ax,[('fail','Failed handoffs'),('double_ok','Points with two valid charts'),
                                  ('band_components','Connected components')]):
        obs = [[int(r[p+'_'+key]) for r in g] for p in ('before','after')]
        per_seed(a,obs,['Original gate','Cycle metric'],[GRAY,GREEN])
        a.set_title(title,color=DARK,fontsize=11,loc='left')
        if key!='fail':
            lo,hi = np.min(obs),np.max(obs)
            a.set_ylim(lo-(hi-lo)*.1,hi+(hi-lo)*.1)
        a.set_xlim(-.4,1.4)
    save(fig,path/'echo_handoffs.png')


def clean_grid(path):
    g = data(path,'fine',domain='U')
    labels = ('Source','Center','Ring','Dense','Buffer')
    configs = ('diffusion_7','diffusion_6','clean_6','diffusion_3')
    names = ('D11','D23','AE23','D11 local')
    fig,ax = axes('Folds near the boundary of a Klein chart',
                  '512 × 512 shifted grid   /   fixed gate   /   three selected fits plus the separate Local case   /   D = diffusion',n=2)
    x = np.arange(len(labels))
    for code,title,color in zip(configs,names,[RED,BLUE,GREEN,GOLD]):
        fit = [r for r in g if r['stem'].endswith(code) and r['seed']==('11' if code[-1]!='6' else '23')]
        arms = [subset(fit,arm=a.lower()) for a in labels]
        assert all(len(q)==8 for q in arms)
        for a,values in zip(ax,[[total(v,'flips') for v in arms],
                               [min(float(r['sigma_min']) for r in v) for v in arms]]):
            a.plot(x,values,'o-',ms=5,color=color,label=title,alpha=.94)
    ax[0].set_title('Edges with a sign reversal',fontsize=11,loc='left',color=DARK)
    ax[1].set_title('Smallest tangent singular value',fontsize=11,loc='left',color=DARK)
    ax[1].set_yscale('log')
    for a in ax:
        a.set_xticks(x,labels)
    ax[0].legend(frameon=False,ncol=2,fontsize=9)
    save(fig,path/'echo_orientation.png')


def samples(path):
    g = data(path,'comparison')
    systems = [*SHAPES,'lorenz']
    fig,ax = axes('Adjusting the penalty for noise brings W1 back near the original gate',
                  'Mean and training-seed range   /   log scale, lower is better   /   5,000 samples × 3 draws per fit',n=2,height=4.9)
    fig.subplots_adjust(bottom=.245)
    for a,mode in zip(ax,('soft','hard')):
        for i,(arm,title,col) in enumerate([('prior','Original gate',GRAY),('metric','Constant',RED),
                                           ('tempered','Noise-adjusted',GREEN)]):
            batch = [subset(g,name=n,arm=arm,mode=mode)[0] for n in systems]
            x = np.arange(6)+(i-1)*.19
            y = np.array([float(r['w1']) for r in batch])
            bounds = np.array([[float(r[key]) for r in batch] for key in ('w1_min','w1_max')])
            a.errorbar(x,y,yerr=np.abs(bounds-y),color=col,fmt='o',ms=5,lw=1.2,capsize=2,label=title)
        a.set_yscale('log')
        a.set_title(mode.title(),fontsize=11,loc='left',color=DARK)
        a.set_xticks(np.arange(6),[*TITLES,'Lorenz'],rotation=20,ha='right')
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9)
    save(fig,path/'echo_generation.png')


def motion(path):
    g = data(path,'motion')
    fig,ax = axes('Which perturbations move the learned coordinates?',
                  'Diffusion / clean AE   /   same direction and observation   /   below 1 means less spurious motion with diffusion',
                  height=4.7)
    for a,(direction,title) in zip(ax,[('tangent','Tangent control'),('native','Normal within the data span'),
                                        ('outside','Normal outside the data span')]):
        a.axhline(1,ls='--',color=GRAY,lw=1)
        ratios = []
        for i,n in enumerate(SHAPES):
            arm = subset(g,name=n,direction=direction)
            vals = [float(subset(arm,phase='diffusion',seed=s)[0]['drift'])/
                    float(subset(arm,phase='clean',seed=s)[0]['drift']) for s in ('11','17','23')]
            ratios.extend(vals)
            a.scatter(i+np.array([-.11,0,.11]),vals,s=27,c=[GREEN if u<1 else RED for u in vals])
            a.plot([i-.25,i+.25],[np.median(vals)]*2,lw=1.5,color=DARK)
        a.set_title(title,color=DARK,fontsize=10.5,loc='left')
        a.set_xticks(np.arange(5),TITLES,rotation=27,ha='right')
        a.set_yscale('log')
        a.set_ylim(min(.5,min(ratios)*.74),max(1.35,max(ratios)*1.35))
    save(fig,path/'echo_motion.png')


def series(path):
    g = data(path,'series')
    fig,ax = axes('One cycle metric across 11 real time series',
                  'Frozen v7 experts   /   positive values mean lower error   /   full test windows and three paired generation draws',
                  n=2,height=5.9)
    fig.subplots_adjust(left=.153,bottom=.115,top=.76)
    names = list(dict.fromkeys(r['name'] for r in g))
    labels = ('Ausgrid','London','Pedestrian','Solar-Energy','Traffic','Appliances','ETTh1','ETTm1',
              'Weather','CAMELSH','SDWPF')
    for a,field,title in zip(ax,('full','w1'),('Test error reduction (%)','W1 reduction (%)')):
        a.set_title(title,fontsize=11,loc='left',color=DARK)
        a.axvline(0,color=GRAY,lw=1)
        for j,(m,col) in enumerate(zip(('soft','hard'),(BLUE,GREEN))):
            vals = []
            for n in names:
                old,new = (float(subset(g,name=n,mode=m,arm=t)[0][field]) for t in ('prior','metric'))
                vals.append((1-new/old)*100)
            y = np.arange(len(vals))+(j-.5)*.28
            a.barh(y,vals,height=.25,label=m.title(),color=col)
        a.set_yticks(np.arange(len(names)),labels if a is ax[0] else [])
        a.invert_yaxis()
        for cut in (4.5,8.5):
            a.axhline(cut,color='#8396ab',ls='--',lw=.8)
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=2,frameon=False,fontsize=9)
    save(fig,path/'echo_series.png')


def fields(path):
    g = data(path,'field_comparison')
    names = ('lo','ks','cylinder','fhn_stable')
    fig,ax = axes('Does the same chart learner transfer to native fields?',
                  'Hard readout   /   relative to v7 with the same Gaussian draws   /   below zero means a larger error',
                  n=2,height=4.55)
    fig.subplots_adjust(bottom=.22)
    for a,key,title in zip(ax,('rec_drop','w1_drop'),('NRMSE reduction (%)','W1 reduction (%)')):
        a.set_title(title,color=DARK,fontsize=11,loc='left')
        a.axhline(0,color=GRAY,lw=1)
        for i,(arm,desc,color) in enumerate([('metric','Native backbone + metric',GRAY),
                                            ('2d','64 inputs, K = 2d',BLUE),('4d','64 inputs, K = 4d',GREEN)]):
            values = [float(subset(g,name=n,arm=arm,mode='hard')[0][key]) for n in names]
            a.bar(np.arange(len(names))+(i-1)*.24,values,width=.225,color=color,label=desc)
        a.set_xticks(np.arange(len(names)),['LO','KS','Cylinder','Periodic FHN'])
    fig.legend(*ax[0].get_legend_handles_labels(),loc='lower center',ncol=3,frameon=False,fontsize=9)
    save(fig,path/'echo_fields.png')


def main(path=RESULT):
    for draw in (handoffs,clean_grid,samples,motion):
        draw(path)
    if (path/'echo_series.csv').exists():
        series(path)
    if (path/'echo_field_comparison.csv').exists():
        fields(path)


if __name__=='__main__':
    main()
