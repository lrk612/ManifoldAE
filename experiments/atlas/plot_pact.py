"""Matched branches of gate training and decoder-only fine tuning."""
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


TAGS = ('start','unordered','unordered_fit','unordered_repair')
COLORS = ['#627889','#c15a2b','#268a82','#265888']
INK = '#163145'


def outcomes(readout,samples,case,tag):
    batch = [r for r in readout if r['case']==case and r['tag']==tag and
             (case!='ks' or r['split']=='bursts')]
    draws = [r for r in samples if r['case']==case and r['tag']==tag]
    if len(batch)!=(1 if case=='ks' else 8) or len(draws)!=4:
        raise ValueError('Unexpected batch count.')
    def total(key):
        return sum(int(r[key]) for r in batch)
    return (total('roots'),total('failed')/(2*total('valid')),total('uncovered'),
            mean(float(r['soft']) for r in batch),mean(float(r['soft_w1']) for r in draws))


def plot(folder):
    readout = rows(folder/'pact_readout.csv')
    samples = rows(folder/'pact_samples.csv')
    fig,axes = plt.subplots(5,3,figsize=(12.6,8.3))
    fig.subplots_adjust(left=.155,right=.98,bottom=.095,top=.841,hspace=.27,wspace=.16)
    labels = ('Original','Gate only','Gate + position and tangent','Gate + position, tangent and re-entry')
    fig.text(.033,.949,'Chart separation and seam repair',fontsize=18,weight='bold',color=INK)
    for x,color,name in zip([.035,.176,.327,.619],COLORS,labels):
        fig.text(x,.905,'■',fontsize=12,color=color)
        fig.text(x+.018,.905,name,fontsize=10,color=INK)
    for j,(case,title) in enumerate(zip(('ks','l8','l23'),('KS test bursts','Lorenz K8','Lorenz K23'))):
        a = np.array([outcomes(readout,samples,case,t) for t in TAGS])
        for i,(label,fmt) in enumerate(zip(('Intersections','Failed directions','Uncovered frames',
                                             'Soft error','Soft W1'),(',d','.2%',',d','.5f','.5f'))):
            ax = axes[i,j]
            v = a[:,i]
            low = max(0.,v.min()-.36*max(np.ptp(v),.04*v.max()))
            high = v.max()+.61*max(np.ptp(v),.04*v.max())
            ax.set_ylim(low,high)
            ax.set_xlim(-.43,3.43)
            ax.spines[:].set_visible(False)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.patch.set_facecolor('#f3f6f8')
            if not i:
                ax.set_title(title,color=INK,fontsize=12,weight='bold',pad=8)
            if not j:
                ax.text(-.055,.5,label,color=INK,fontsize=10.5,ha='right',va='center',transform=ax.transAxes)
            ax.axhline(v[0],ls=(0,(3,3)),color='#b6c5cf',lw=1)
            ax.plot([0,1],v[:2],c='#abbac5',lw=1.55)
            ax.plot([1,2,3],v[1:],c='#abbac5',lw=1.55)
            ax.scatter(range(4),v,c=COLORS,s=48,zorder=4,edgecolor='white',lw=1)
            for k,x in enumerate(v):
                text = format(int(x) if i in (0,2) else x,fmt)
                ax.annotate(text,(k,x),xytext=(0,8),textcoords='offset points',
                            color=INK,ha='center',fontsize=9.6,
                            bbox=dict(boxstyle='round,pad=.08',fc='#f3f6f8',ec='none'))
    fig.text(.034,.04,'Lower is better. Each panel has its own scale. Dashed lines mark the original model. '
             'Lorenz counts combine eight batches. W1 uses four draws.',fontsize=9,color=INK)
    fig.savefig(folder/'pact_transfer.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
