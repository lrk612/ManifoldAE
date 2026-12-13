"""Plot training-seed means for KS and totals across held-out Lorenz starts."""
from pathlib import Path
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter, StrMethodFormatter
import numpy as np

from report import rows
from chord_report import variant


HERE = Path(__file__).resolve().parent/'results'
KEYS = ('original','midpoint','foot')
NAMES = ('Original','Midpoint','Perpendicular foot')
COLORS = ('#536780','#d77826','#007c70')


def main():
    p = rows(HERE/'burst_profile.csv')
    records = rows(HERE/'chords.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#c2cbd2',
                         'text.color':'#172e43','xtick.color':'#51616e','ytick.color':'#51616e'})
    fig,axes = plt.subplots(2,2,figsize=(11.3,7.1))
    fig.subplots_adjust(left=.077,right=.978,top=.84,bottom=.11,wspace=.21,hspace=.76)
    steps = np.arange(21)
    for i,(key,color) in enumerate(zip(KEYS,COLORS)):
        data = [v for v in p if variant(v['tag'])==key]
        for ax,stat in zip(axes[0],('either','hard')):
            def value(v):
                return float(v[stat])/(int(v['n']) if stat=='either' else 1)
            values = np.array([[value(v) for v in data if int(v['step'])==t] for t in steps])
            ax.plot(.05*steps,values.mean(1),label=NAMES[i],color=color,lw=2.1,marker='o',
                    markersize=3.5,markevery=5)
            ax.fill_between(.05*steps,values.min(1),values.max(1),color=color,alpha=.10,lw=0)
        for ax,stat in zip(axes[1],('test_bad','actual_bad')):
            data = [v for v in records if v['variant']==key and v['name']=='lorenz']
            values = [sum(int(v[stat]) for v in data if v['K']==k) for k in ['8','22','23','30']]
            bars = ax.bar(np.arange(4)+(i-1)*.265,values,width=.24,color=color)
            ax.bar_label(bars,fontsize=8.5,padding=3)
    titles = ['Frames in a failing pair','Hard reconstruction NRMSE',
              'Failing held-out pairs','Failed temporal neighbourhoods']
    for ax,t in zip(axes.flat,titles):
        ax.set_title(t,loc='left',fontsize=11,pad=10,color='#314557')
        ax.tick_params(length=0,pad=6)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e8ed',lw=.8)
    axes[0,0].yaxis.set_major_formatter(PercentFormatter(1,0))
    axes[0,0].set_ylim(.15,.41)
    axes[0,1].set_yticks(np.arange(.010,.0201,.002))
    axes[0,1].yaxis.set_major_formatter(StrMethodFormatter('{x:.3f}'))
    for ax in axes[0]:
        ax.set_xlim(-.01,1.01)
        ax.set_xticks(np.linspace(0,1,5))
        ax.set_xlabel('Elapsed time in each burst',color='#51616e',labelpad=6)
    for ax,top in zip(axes[1],(1490,110)):
        ax.set_ylim(0,top)
        ax.set_xticks(np.arange(4),['K = 8','K = 22','K = 23','K = 30'])
    fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=3,frameon=False,loc='upper left',
               bbox_to_anchor=(.065,1),columnspacing=2.2)
    fig.text(.077,.913,'KS    /    428 held-out bursts    ·    mean and range over five fine-tuning seeds',
             weight='bold',fontsize=12)
    fig.text(.077,.437,'Lorenz    /    20 held-out trajectories    ·    40,000 frames per configuration',
             weight='bold',fontsize=12)
    fig.text(.077,.024,'A failing pair violates the sufficient secant condition. A failed neighbourhood has a reconstruction error above 0.05.',
             color='#51616e',fontsize=9)
    fig.savefig(HERE/'chords.png',dpi=152)
    plt.close(fig)


if __name__=='__main__':
    main()
