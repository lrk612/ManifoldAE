"""Show all paired noises and separate the severity of each collision from counts."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from fiber_report import CORRECTIONS
from plot_hinge import CASES,changes
from report import HERE,rows


INK,TEAL,BLUE,ORANGE = '#1a3247','#007f78','#345cac','#c35327'
CHOICES = ('double','double_plain','double_guard','double_one','double_four','double_both')
NAMES = ('double','double_plain','double_guard','double_one','double_four','double_both')


def panel(title,subtitle):
    fig,axs = plt.subplots(3,3,figsize=(12,10.6))
    fig.subplots_adjust(left=.138,right=.959,top=.852,bottom=.079,wspace=.28,hspace=.43)
    fig.text(.043,.947,title,fontsize=17,color=INK,weight='bold')
    fig.text(.043,.912,subtitle,fontsize=10.5,color=INK)
    for j,(_,caption) in enumerate(CASES):
        axs[0,j].set_title(caption,loc='left',pad=12,fontsize=13,color=INK,weight='bold')
    return fig,axs


def axis(ax,labels,col,name,integer=False,zero=True):
    ax.set_yticks(range(len(labels)),labels if not col else ['']*len(labels))
    ax.set_ylim(len(labels)-.5,-.55)
    ax.tick_params(labelsize=9.5,pad=6,length=0,colors=INK)
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5,integer=integer))
    ax.set_xlabel(name,color=INK,labelpad=6)
    ax.set_axisbelow(True)
    ax.grid(axis='x',lw=.6,color='#dde4ea')
    if zero:
        ax.axvline(0,lw=1,color='#8193a2')
    for spine in ax.spines.values():
        spine.set_visible(False)


def primary(data,c,t):
    return [r for r in data if r['case']==c and r['tag']==t and
            (c!='ks' or r['split']=='bursts')]


def diff(ax,x,y):
    ax.barh(y,x,height=.45,color=np.where(x<=0,TEAL,ORANGE))
    ax.margins(x=.12)


def decoder(dest,data,samples):
    fig,axs = panel('Local inverse updates at fixed coordinates',
                     'Change from refine. Negative values indicate improvement. Small dots show all eight paired noise seeds.')
    for j,(c,_) in enumerate(CASES):
        a,b,d = axs[:,j]
        y = np.arange(len(CHOICES))
        for ax,field,unit,name in [(a,'failed',1,'Change in failed directions'),
                                   (b,'soft',1000,'Change in Soft NRMSE  × 1,000')]:
            def metric(t):
                v = [float(r[field]) for r in primary(data,c,t)]
                return sum(v) if field=='failed' else np.mean(v)
            z = unit*(np.array([metric(t) for t in CHOICES])-metric('refine'))
            axis(ax,NAMES,j,name,field=='failed')
            diff(ax,z,y)
        axis(d,NAMES,j,'Change in generation W1  × 1,000')
        for offset,key,col in [(-.16,'soft_w1',BLUE),(.16,'hard_w1',ORANGE)]:
            for i,t in enumerate(CHOICES):
                v = 1000*changes(samples,c,t,key)
                d.scatter(v,i+offset+np.linspace(-.06,.06,len(v)),s=10,color=col,alpha=.45)
                d.scatter(v.mean(),i+offset,s=30,marker='D',color=col,edgecolor='white',lw=.5)
    handles = [Line2D([],[],color=k,marker='D',lw=0,label=v)
               for k,v in [(BLUE,'Soft mean'),(ORANGE,'Hard mean')]]
    fig.legend(handles=handles,frameon=False,ncol=2,loc='lower center',bbox_to_anchor=(.54,0))
    fig.savefig(dest/'fiber_decode.png',dpi=155)
    plt.close(fig)


def severity(dest,data):
    tags = ('double',*CORRECTIONS)
    fig,axs = panel('Which collisions does the training filter retain?',
                     'Upper row uses training segments. The other rows use held trajectories. A pair can cause two endpoint errors.')
    filters = rows(dest/'fiber_filter.csv')
    for j,(c,_) in enumerate(CASES):
        a,b,d = axs[:,j]
        axis(a,('All','> 0.01','> 0.05','> 0.10'),j,'Training pairs retained  (%)',zero=False)
        a.set_xlim(0,102)
        f = [r for r in filters if r['case']==c and r['order']=='original']
        for i,r in enumerate(f):
            n = int(r['n'])
            if n:
                for field,k in [('near','#b8c9db'),('member','#7ba8c8'),('aligned',BLUE),('flip',TEAL)]:
                    a.barh(i,100*int(r[field])/n,height=.48,color=k)
                if not int(r['flip']):
                    a.text(2,i,'0 retained',va='center',color=INK,fontsize=9)
            else:
                a.text(2,i,'No pairs',va='center',fontsize=9,color=INK)
        axis(b,tags,j,'Held crossings',True,False)
        axis(d,tags,j,'Worst error lower bound  (%)',False,False)
        for i,t in enumerate(tags):
            r = primary(data,c,t)
            total = sum(int(v['roots']) for v in r)
            bad = sum(int(v['root_bound_bad']) for v in r)
            bound = 100*max(float(v['root_bound_max']) for v in r)
            b.barh(i,total,height=.45,color=BLUE)
            b.text(total,i,'  '+str(total),va='center',color=INK,fontsize=9)
            d.barh(i,bound,height=.45,color=ORANGE if bad else TEAL)
            d.text(.06,i,str(bad)+' above 5%',transform=d.get_yaxis_transform(),
                   va='center',color='white',fontsize=9)
        b.margins(x=.22)
        d.set_xlim(0,max(5.2,d.get_xlim()[1]))
        d.axvline(5.,ls=':',lw=1.4,color=INK)
    handles = [Line2D([],[],color=k,lw=5,label=v) for k,v in
               [('#b8c9db','Near'),('#7ba8c8','In chart'),(BLUE,'Aligned'),(TEAL,'Switched sides')]]
    fig.legend(handles=handles,frameon=False,ncol=4,loc='lower center',bbox_to_anchor=(.54,0))
    fig.savefig(dest/'fiber_roots.png',dpi=155)
    plt.close(fig)


def plot(dest):
    data = rows(dest/'fiber_readout.csv')
    decoder(dest,data,rows(dest/'fiber_samples.csv'))
    severity(dest,data)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dest',type=Path,default=HERE/'results')
    plot(p.parse_args().dest)
