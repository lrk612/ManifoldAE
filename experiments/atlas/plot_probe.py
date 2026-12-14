"""Separate position checks from the accuracy of the chart transitions."""
from matplotlib import pyplot as plt
import numpy as np

from plot_surface import INK,SLATE,TEAL,ORANGE
from report import HERE,rows


def plot(root):
    items = [r for r in rows(root/'probe_scores.csv') if r['mode']=='bound']
    transitions = [r for r in rows(root/'probe_overlap.csv') if r['mode']=='bound']
    fig,axes = plt.subplots(1,3,figsize=(12.1,4.9),sharey=True)
    fig.subplots_adjust(left=.12,right=.95,top=.69,bottom=.19,wspace=.38)
    fig.text(.04,.92,'Switching between charts',color=INK,fontsize=18,weight='semibold')
    fig.text(.04,.835,'Bounded coordinate update   /   A dot represents one training seed. Labels give the maximum across seeds.',
             color=SLATE,fontsize=10.5)
    for ax,(source,key,title,color) in zip(axes,[
        (items,'hard','Hard NRMSE',TEAL),(items,'mesh_gap_max','Worst decoded gap',TEAL),
        (transitions,'triple_c1_max','Worst three-chart derivative error',ORANGE)]):
        ax.set_title(title,loc='left',color=INK,pad=14,fontsize=11,weight='semibold')
        ax.set_yticks(range(4),['Sphere','Torus','Möbius','Klein'])
        ax.set_xscale('log')
        ax.set_ylim(3.55,-.55)
        ax.spines[:].set_visible(False)
        ax.tick_params(axis='both',which='both',length=0,labelsize=10,colors=SLATE,pad=8)
        ax.grid(axis='x',color='#e2e9ec')
        allvals = []
        for i,name in enumerate(['sphere','torus','mobius','klein']):
            batch = [r for r in source if r['name']==name and r.get(key)]
            if not batch:
                ax.text(.05,i,'No triple observed',transform=ax.get_yaxis_transform(),va='center',color=SLATE)
                continue
            v = [float(r[key]) for r in batch]
            allvals.extend(v)
            ax.plot([min(v),max(v)],[i,i],color=color,alpha=.5)
            ax.scatter(v,[i+.105*(int(r['seed'])-2) for r in batch],color=color,s=36,
                       edgecolor='white',linewidth=.6,zorder=3)
            ax.annotate(f'{max(v):.2g}',xy=(max(v),i),xytext=(9,0),color=INK,fontsize=9,
                        textcoords='offset points',ha='left',va='center')
        ax.set_xlim(min(allvals)*.68,max(allvals)*4.8)
    fig.text(.04,.035,'All horizontal axes use a logarithmic scale. Three-chart errors compare the direct and composed coordinate changes.',
             color=SLATE,fontsize=9.7)
    fig.savefig(root/'probe_transition.png',dpi=168,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
