"""Paired network comparisons, sampling interval checks and retained failures."""
import numpy as np

from plot_basin import axes,per_seed
from plot_island import GREEN,GOLD,GRAY,DARK,BLUE,RED,RESULT,save,rows,subset


def data(path,part,**filters):
    return subset(rows(path/f'span_{part}.csv'),**filters)


def total(group,key):
    return sum(int(r[key]) for r in group)


def title(ax,label):
    ax.set_title(label,loc='left',fontsize=11,color=DARK)


def physical(path):
    g = data(path,'field',phase='diffusion')
    fig,ax = axes('Can both experts reconstruct both frames?',
                  'Native fields   /   3 seeds and 2 expert counts   /   original frame spacing   /   marker shows the pooled rate',n=2)
    names = ['ks','fhn_stable','cylinder','lo']
    for a,key,label in zip(ax,('both_ok','safe'),('Both decoders pass','Both pass and stay inside both candidate bands')):
        for i,(arm,gate,c,name) in enumerate([('frozen','original',GRAY,'Original'),
                                              ('frozen','fitted',BLUE,'Rescaled'),
                                              ('replay','fitted',GOLD,'Replay'),
                                              ('collar','fitted',GREEN,'Expanded')]):
            values = []
            for system in names:
                h = subset(g,name=system,arm=arm,gate=gate)
                values.append(100*total(h,key)/total(h,'switches'))
            a.scatter(np.arange(4)+.13*(i-1.5),values,s=41,color=c,label=name,zorder=4)
        a.set_xticks(np.arange(4),['KS','FHN','Cylinder','LO'])
        a.set_ylim(-7,109)
        a.set_xlim(-.5,3.5)
        a.set_yticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
        title(a,label)
    ax[1].legend(loc='lower center',bbox_to_anchor=(.5,-.32),frameon=False,ncol=4,
                 columnspacing=1,handletextpad=.3,fontsize=9)
    save(fig,path/'span_field.png')


def cylinder(path):
    g = data(path,'cylinder',gate='fitted')
    fig,ax = axes('Cylinder at four sampling intervals',
                  'Same 6 networks   /   same initial condition   /   100 original frames reproduced exactly   /   no interpolation')
    rates = (1,2,4,8)
    x = np.arange(4)
    for label,key,c,style in [('Both decode','both_ok',BLUE,'o-'),('Both in band','inside',GOLD,'s--'),
                               ('Both conditions','safe',GREEN,'x:')]:
        y = [total(subset(g,rate=r),key) for r in rates]
        ax[0].plot(x,y,style,color=c,label=label,alpha=.95,mfc='none')
    ax[0].set_xticks(x,['200','100','50','25'])
    ax[0].set_ylim(-5,96)
    ax[0].set_xlabel('Solver steps between frames',color=GRAY,fontsize=9)
    ax[0].legend(frameon=False,fontsize=8,loc='lower center')
    title(ax[0],'Full field, 90 switches')
    p = data(path,'parity',kind='projection')
    regions = ['all','core','fluid']
    for j,(split,c) in enumerate([('even',GREEN),('odd',RED)]):
        y = [float(subset(p,split=split,region=a)[0]['nrmse']) for a in regions]
        ax[1].bar(np.arange(3)+.31*(j-.5),y,width=.31,color=c,label=split.capitalize())
    ax[1].set_xticks(np.arange(3),['All','Core','Fluid'])
    ax[1].set_yscale('symlog',linthresh=1.e-4)
    ax[1].axhline(.05,ls='--',lw=1,color=GRAY)
    ax[1].legend(loc='upper right',frameon=False,fontsize=8)
    title(ax[1],'Projection residual, 25 steps')
    s = subset(p,split='odd')
    share = [100*float(subset(s,region=r)[0]['energy_share']) for r in ['core','solid_edge','mixed','fluid']]
    ax[2].barh(np.arange(4),share,color=[RED,GOLD,BLUE,GREEN],height=.52)
    ax[2].set_yticks(np.arange(4),['Core','Edge','Mixed','Fluid'])
    ax[2].invert_yaxis()
    ax[2].set_xlim(0,110)
    for i,v in enumerate(share):
        ax[2].text(v+1.7,i,f'{v:.3g}%',va='center',color=DARK,fontsize=9)
    title(ax[2],'Odd steps, squared residual share')
    save(fig,path/'span_cylinder.png')


def klein(path):
    g = data(path,'head_geometry',arm='metric',n=384)+data(path,'inverse_geometry',arm='metric',n=384)
    s = data(path,'surface')
    arms = ['head','anchor','patch']
    labels = ['Head only','+ Points','+ Patches']
    fig,ax = axes('Refitting the inverse after a coordinate change',
                  'Klein   /   3 affected diffusion models including a separate counterexample   /   matched gate training')
    for code,name,c in [('11_diffusion_7','Seed 11',BLUE),('23_diffusion_6','Seed 23',GOLD),
                        ('11_diffusion_3','Seed 11, other partition',GREEN)]:
        for a,field,values in zip(ax,['hard','seam_side_max','seam_c1_max'],[g,s,s]):
            y = [float(subset(values,stem='klein_1_'+code,update=arm)[0][field]) for arm in arms]
            a.plot(range(3),y,'o-',color=c,label=name,ms=5)
    for a,label in zip(ax,['Hard NRMSE, 384² grid','Worst error on either side','Largest tangent discrepancy']):
        a.set_xticks(range(3),labels)
        a.set_xlim(-.15,2.15)
        title(a,label)
    ax[1].legend(ncol=3,loc='upper center',bbox_to_anchor=(.5,-.18),frameon=False,fontsize=9)
    save(fig,path/'span_klein.png')


def flow(path):
    a = data(path,'flow')
    b = data(path,'apply')
    fig,ax = axes('Switching on the Lorenz flow at finer time intervals',
                  '9 diffusion models   /   same physical trajectories   /   38 bisections per bracket   /   hidden ties excluded from root errors')
    rates = [1,4,8,16]
    for g,arm,c,lab in [(a,'prior',GRAY,'Original gate'),(a,'metric',BLUE,'Cycle metric'),
                         (b,'metric',GREEN,'Metric + inverse update')]:
        for pane,col in zip(ax,['fail','tie_fail','velocity_gap_p95']):
            blocks = [subset(g,grid=n,arm=arm) for n in rates]
            vals = [total(v,col) if col!='velocity_gap_p95' else np.mean([float(k[col]) for k in v])
                    for v in blocks]
            pane.plot(range(4),vals,'o-',color=c,label=lab,ms=5,lw=1.6)
    for panel,lab in zip(ax,['Failed adjacent-frame switches','Visible ties over tolerance','Tangent gap, mean of model P95s']):
        panel.set_xticks(range(4),[f'{n}×' for n in rates])
        panel.set_ylim(bottom=0)
        title(panel,lab)
    ax[1].legend(ncol=3,frameon=False,loc='upper center',bbox_to_anchor=(.5,-.18),fontsize=9)
    save(fig,path/'span_flow.png')


def transfer(path):
    g = data(path,'ablation',phase='diffusion',test_seed=451195)
    fig,ax = axes('Does a better inverse also improve chart transitions?',
                  'Lorenz   /   9 matched diffusion models   /   new initial conditions (451195)   /   dark bars show the means')
    for a,col,lab in zip(ax,['hard','fail','double_ok'],
                         ['Hard NRMSE','Failed adjacent-frame switches','Frames with two valid charts']):
        v = [[float(r[col]) for r in sorted(subset(g,update=arm),key=lambda r:r['stem'])]
             for arm in ['base','head','decoder','anchor']]
        per_seed(a,v,['Base','Head only','Inverse only','Both'],[GRAY,GOLD,BLUE,GREEN])
        if col!='fail':
            lo,hi = np.min(v),np.max(v)
            a.set_ylim(lo-(hi-lo)*.1,hi+(hi-lo)*.1)
        title(a,lab)
    save(fig,path/'span_transfer.png')


def main(path=RESULT):
    for plot in (klein,flow,transfer,physical,cylinder):
        plot(path)


if __name__=='__main__':
    main()
