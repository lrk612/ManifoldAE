"""Paired geometry and generation differences. Each dot uses its own base model."""
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from statistics import mean

from report import HERE,NAMES,rows


def draw():
    root = HERE/'results'
    data = rows(root/'step_mesh.csv')
    scores = {(r['name'],int(r['seed']),r['tag']):r for r in data}
    fig,axes = plt.subplots(1,3,figsize=(11.8,4.65))
    fig.subplots_adjust(left=.145,right=.967,bottom=.24,top=.78,wspace=.25)
    colors = ('#275F91','#166F63','#835799')
    panels = [('hard','Hard NRMSE',(-4,72),[0,20,40,60]),
              ('transition_c1_max','Max transition error  /  C¹',(-4,88),[0,20,40,60,80]),
              ('soft_w1','Soft generation  /  W₁',(-4,4),[-4,-2,0,2,4])]
    labels = ['Circle','Sphere','Torus','Möbius','Klein']
    for index,(ax,(column,title,limits,ticks)) in enumerate(zip(axes,panels)):
        ax.set_xlim(*limits)
        ax.set_xticks(ticks)
        ax.xaxis.set_major_formatter(PercentFormatter(xmax=100,decimals=0))
        ax.grid(axis='x',color='#DFE6EB',lw=.8)
        ax.axvline(0,color='#788C96',lw=1.)
        ax.set_ylim(-.56,4.56)
        ax.set_yticks([4,3,2,1,0],labels if index==0 else ['']*5)
        ax.tick_params(length=0,pad=8,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_title(title,fontsize=11.5,loc='left',fontweight='semibold',pad=13)
        ax.set_axisbelow(True)
        for k,name in enumerate(NAMES):
            y = 4-k
            vals = []
            seeds = (1,4,5) if name!='klein' else (1,4,5,6,7)
            for j,seed in enumerate(seeds):
                old,new = (float(scores[name,seed,label][column]) for label in ('base','safe'))
                delta = 100*(1.-new/old)
                if not limits[0]<=delta<=limits[1]:
                    raise ValueError(f'Axis misses {delta} for {column}.')
                vals.append(delta)
                ax.scatter(delta,y+.124*(j-(len(seeds)-1)/2),s=25,
                           color=colors[index] if delta>=0 else '#C45532',zorder=4)
            ax.hlines(y,min(vals),max(vals),color='#A6B7C0',lw=1.1)
            ax.plot(mean(vals),y,'|',color='#172835',ms=11,markeredgewidth=1.8,zorder=5)
            if k<4:
                ax.axhline(y-.5,color='#E9EEF0',lw=.75)
    fig.text(.06,.93,'Effect of a single coordinate update',fontsize=15,fontweight='semibold')
    fig.text(.06,.09,'Relative error reduction from the same starting model.   '
             'Each dot is one paired run.   Black ticks show means.',color='#3F535D',fontsize=10)
    fig.text(.06,.033,'Orange indicates an increase in error.   '
             'Klein has five runs. The other manifolds have three each.',color='#6A4140',fontsize=9.4)
    fig.savefig(root/'step.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    draw()
