"""Pair a reconstruction change with its cost on the very same switch edges."""
from math import sqrt
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from report import HERE,rows


def scores(data,case,tag):
    batch = [r for r in data if r['case']==case and r['tag']==tag and
             (case.startswith('l') or r['split']=='bursts')]
    value = sqrt(mean(float(r['hard'])**2 for r in batch))
    return value,sum(int(r['fail']) for r in batch),sum(int(r['switches']) for r in batch)


def draw(root):
    data = rows(root/'lift_scores.csv')
    fig,axes = plt.subplots(1,2,figsize=(11.6,4.7))
    fig.subplots_adjust(left=.162,right=.978,bottom=.23,top=.69,wspace=.085)
    names = ['KS','KS  (derivative)','Lorenz  K8','Lorenz  K23']
    cases = ('ks','ks_d','l8','l23')
    reference = [scores(data,case,'base') for case in cases]
    tags = ['full','normal','bounded','smooth']
    labels = ['Full','Normal','Projected','Smooth']
    for index,ax in enumerate(axes):
        ax.set_xlim(0,4)
        ax.set_ylim(0,4)
        ax.set_yticks([3.5,2.5,1.5,.5],names if index==0 else ['']*4)
        ax.set_xticks([.5,1.5,2.5,3.5],labels)
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=7,labelsize=10)
        ax.spines[:].set_visible(False)
        ax.set_title(['Hard NRMSE reduction','Additional failed switches'][index],
                     fontsize=12,loc='left',pad=13,weight='semibold',color='#182f40')
        for row,case in enumerate(cases):
            err,fail,edges = reference[row]
            for col,tag in enumerate(tags):
                e,f,n = scores(data,case,tag)
                if edges!=n:
                    raise ValueError('Unmatched switch counts.')
                v = f-fail if index else 100*(1-e/err)
                label = (f'+{v}' if v else '0') if index else f'{v:.1f}%'
                strength = min(1.,v/16 if index==0 else (v/fail)**.5/1.5)
                end = to_rgb(['#13746b','#bb4827'][index])
                color = tuple((1.-strength)*a+strength*b for a,b in zip(to_rgb('#eff3f4'),end))
                ax.add_patch(Rectangle((col,3-row),1,1,facecolor=color,ec='white',lw=2))
                ax.text(col+.5,3.5-row,label,va='center',ha='center',fontsize=12.5,
                        weight='semibold',color='white' if strength>.59 else '#192f40')
    fig.text(.047,.919,'Changing the decoder at fixed chart coordinates',fontsize=15,weight='semibold')
    fig.text(.047,.12,'Same held-out points and switches in each row. Darker cells indicate a larger relative change.',
             color='#425467',fontsize=10)
    counts = ',  '.join(f'{f:,} / {n:,}' for _,f,n in reference)
    fig.text(.047,.057,'Baseline failures in row order   '+counts+'.',color='#425467',fontsize=10)
    fig.savefig(root/'lift.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


def lengths(root):
    records = rows(root/'lift_length.csv')
    cases = [next(r for r in records if r['tag']=='base' and r['name']=='lo' and r['split']==split)
             for split in ('train','test','union')]
    fig,ax = plt.subplots(figsize=(9.6,4.8))
    fig.subplots_adjust(left=.207,right=.97,top=.75,bottom=.207)
    colors = ['#3e6486','#c55930','#127964']
    for j,(key,caption) in enumerate([('decoded','Current output'),('required','Lower bound at fixed order'),
                                      ('greedy','Reordered observations')]):
        values = [float(r[key]) for r in cases]
        bars = ax.barh([2-i+.23*(1-j) for i in range(3)],values,.18,label=caption,color=colors[j])
        ax.bar_label(bars,fmt='%.2f',padding=5,fontsize=9.6)
    ax.set_yticks([2,1,0],['Train','Held out','Combined'])
    ax.set_xlim(0,234)
    ax.set_xticks([0,50,100,150,200])
    ax.grid(axis='x',color='#dae3e8')
    ax.set_axisbelow(True)
    ax.tick_params(length=0,pad=8)
    ax.spines[:].set_visible(False)
    ax.legend(loc='lower left',bbox_to_anchor=(-.185,1.02),ncol=3,frameon=False)
    fig.text(.059,.925,'LO   /   Total polygon length in observation space',fontsize=15,weight='semibold')
    fig.text(.059,.056,'Fixed experts. Orange gives a necessary length for Hard NRMSE ≤ 0.05. Green uses a different order.',
             color='#425467',fontsize=10)
    fig.savefig(root/'lift_length.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    draw(HERE/'results')
    lengths(HERE/'results')
