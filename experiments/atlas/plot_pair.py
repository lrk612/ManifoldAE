"""Visualize the reference fold and the fitted decoder range separately."""
import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


def draw(root):
    trace = rows(root/'pair_trace.csv')
    data = rows(root/'pair_scores.csv')
    ref = [r for r in trace if r['part']=='reference' and int(r['index'])>=3700]
    series = [r for r in trace if r['part']=='trajectory' and int(r['index'])>=3400]
    def col(records,key):
        return np.array([float(r[key]) for r in records])
    fig,axes = plt.subplots(2,2,figsize=(11.5,7.2))
    fig.subplots_adjust(top=.83,bottom=.14,left=.083,right=.97,hspace=.56,wspace=.25)
    ink,teal,rust,muted = '#183248','#007c76','#bd4a28','#486174'
    fig.text(.052,.937,'LO    /    A corrected training order can still fail on unseen frames',
             color=ink,weight='bold',fontsize=15)
    fig.text(.052,.893,'Two scalar experts. The top row uses seed 1. Bottom-right values include all three seeds.',
             color=muted,fontsize=10.3)
    for ax,title in zip(axes.flat,['Reference coordinate near the last turn','Learned coordinate of expert 1',
                                   'Hard reconstruction error per frame','Test coverage and coordinate mismatches']):
        ax.set_title(title,loc='left',fontsize=11.5,color=ink,pad=10,weight='semibold')
        ax.spines[:].set_visible(False)
        ax.tick_params(labelsize=9,colors=muted,length=0)
        ax.grid(axis='y',color='#e6ebef')
        ax.set_axisbelow(True)
    ax = axes[0,0]
    t = col(ref,'index')
    e = col(ref,'endpoint')>0
    for key,color,label in [('old',rust,'Original graph'),('new',teal,'Filtered graph')]:
        y = col(ref,key)
        ax.plot(t,y,lw=2,color=color,label=label)
        ax.scatter(t[e],y[e],s=32,color=color,edgecolor='white',zorder=3)
    ax.set_xticks([3700,3800,3858,4000,4095])
    ax.set_xlabel('Training sample index',fontsize=9.2,color=muted)
    ax.legend(frameon=False,fontsize=9,loc='lower left')
    ax = axes[0,1]
    t = col(series,'index')
    low,high = float(series[0]['lo']),float(series[0]['hi'])
    ax.axhspan(low,high,facecolor='#dcefea')
    ax.text(6510,.1,'Fitted range',fontsize=9,color=teal)
    ax.plot(t,col(series,'z'),color=ink,lw=2)
    ax = axes[1,0]
    ax.plot(t,col(series,'error'),lw=1.4,color=rust)
    ax.set_ylim(-.06,1.27)
    for ax in [axes[0,1],axes[1,0]]:
        ax.set_xlim(3300,10100)
        ax.set_xticks([4000,5000,6000,7000,8000,9000,10000])
        ax.set_xlabel('Frame index',color=muted,fontsize=9.2)
        for x in (6000,8000):
            ax.axvline(x,ls='--',lw=1,color=muted,alpha=.7)
    for x,label in [(3700,'Training prefix'),(6420,'Validation'),(8790,'Test')]:
        axes[1,0].text(x,1.11,label,fontsize=9,color=muted)
    ax = axes[1,1]
    group = [r for r in data if r['name']=='lo' and r['stage']=='extend' and r['split']=='test']
    ax.set_xlim(-.05,1.08)
    ax.set_ylim(-.52,2.53)
    ax.set_yticks([])
    ax.set_xticks([0,.25,.5,.75,1],['0','25%','50%','75%','100%'])
    ax.grid(axis='x',color='#e6ebef')
    for i,(mode,label) in enumerate([('native','Original fit'),('readout','Extend decoder'),('joint','Extend both')]):
        batch = [r for r in group if r['mode']==mode]
        for dy,key,c,title in [(.14,'outside',muted,'Outside fitted range'),(-.14,'far',rust,'Mismatched neighbor')]:
            v = sum(col(batch,key))/sum(col(batch,'n'))
            ax.barh(2-i+dy,v,.24,color=c,label=title if not i else None)
            ax.text(v+.013,2-i+dy,f'{100*v:.1f}',va='center',color=ink,fontsize=8.5)
        ax.text(-.025,2-i,label,ha='right',va='center',color=muted,fontsize=9)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=2,frameon=False,fontsize=8.5)
    fig.text(.052,.035,'A mismatch means that the closest same-expert code belongs to a frame more than 0.10 normalized units away.',
             fontsize=9.5,color=muted)
    fig.savefig(root/'pair.png',dpi=155,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    draw(HERE/'results')
