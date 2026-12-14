"""Paired position, tangent and in-chart secant checks on fixed chart domains."""
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from report import HERE,rows
from segment_report import FRESH,LORENZ


def plot(folder):
    contacts = rows(folder/'weld_contact.csv')
    pairs = rows(folder/'weld_pairs.csv')
    groups = [('ks',('val_bursts',),'KS A · validation'),('ksd',('val_bursts',),'KS B · validation'),
              ('ks',('bursts',),'KS A · test'),('ksd',('bursts',),'KS B · test'),
              ('l8',LORENZ+FRESH,'Lorenz K8'),('l23',LORENZ+FRESH,'Lorenz K23')]
    ink,gray = '#132f44','#4b6475'
    modes = [('base','Reference','#647e94'),('position','Position only','#c16424'),
             ('secant','Position + tangent + secants','#007e72'),('safe','Guarded update','#6849a6')]
    fig = plt.figure(figsize=(13.4,7.6),facecolor='white')
    def label(x,y,s,size=11,color=ink,weight='normal'):
        fig.text(x,y,s,fontsize=size,color=color,weight=weight,va='center')
    label(.037,.941,'Decoder agreement at switches and stability inside charts',18,weight='bold')
    label(.037,.884,'Paired measurements with the same gate and low-dimensional codes. Lower is better in every column.',11,gray)
    fig.legend(handles=[Line2D([0],[0],color=c,lw=5,label=t) for _,t,c in modes],
               bbox_to_anchor=(.03,.852),loc='upper left',frameon=False,ncol=4,fontsize=10.6,
               labelcolor=ink,handlelength=1.4,columnspacing=2.3)
    for col,(left,title,key) in enumerate(zip((.17,.445,.72),
            ('Position gap · P95','Velocity gap · P95','Failing secant pairs'),
            ('gap_p95','velocity_p95','after'))):
        label(left,.751,title,12,weight='bold')
        ax = fig.add_axes([left,.148,.235,.568])
        ax.set_ylim(5.53,-.53)
        ax.set_yticks(range(6),[s for _,_,s in groups] if not col else [])
        ax.tick_params(axis='both',colors=gray,labelsize=10,length=0,pad=10)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e3ebee',lw=.8)
        for y in (1.5,3.5):
            ax.axhline(y,color='#b5c7d2',lw=.8)
        for i,(case,splits,_) in enumerate(groups):
            for j,(tag,_,color) in enumerate(modes):
                data = contacts if col<2 else pairs
                values = [float(r[key]) for r in data if r['case']==case and r['split'] in splits and r['tag']==tag]
                if len(values)!=len(splits):
                    raise ValueError('Incomplete grid.')
                v = mean(values) if col<2 else sum(values)
                y = i+.195*(j-1.5)
                ax.barh(y,v,height=.139,color=color)
                text = [f'{v:.4f}',f'{v:.3f}',f'{v:,.0f}'][col]
                ax.annotate(text,(v,y),xytext=(4,0),textcoords='offset points',fontsize=9.1,color=ink,va='center')
        ticks = [(0,.02,.04,.06),(0,1,2,3),(0,4000,8000,12000)][col]
        ax.set_xticks(ticks,[f'{v:g}' if col!=2 else f'{v:,}' for v in ticks])
        ax.set_xlim(0,[.065,3.55,13300][col])
    label(.037,.058,'KS uses perturbed trajectories. Lorenz averages four per-seed P95 values and sums pair counts. Compare methods within each row.',10,gray)
    fig.savefig(folder/'weld_contact.png',dpi=170)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
