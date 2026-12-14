"""Compare the composition of seam errors with the worst local excursions."""
from math import sqrt

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from report import HERE,rows


CASES = [('ks','KS 1'),('ksd','KS 2'),('l8','Lorenz K8'),('l23','Lorenz K23')]
PEAKS = [('tie','Tie','o','#19766e'),('inside','Shared endpoint','s','#4361a5'),
         ('beyond','Other endpoint','^','#bf522e')]


def aggregate(data,case,tag):
    subset = [r for r in data if r['case']==case and r['tag']==tag
              and (case.startswith('ks') or r['split'] in ('20270314','20270321'))]
    at_tie = [r for r in subset if r['part']=='tie']
    def energy(key):
        return sum(int(r['n'])*float(r[key+'_rms'])**2 for r in at_tie)
    total = energy('full')
    rms = sqrt(total/sum(int(r['n']) for r in at_tie))
    peaks = [max(float(r['full_peak']) for r in subset if r['part']==part and r['full_peak'])
             for part,_,_,_ in PEAKS]
    return 100*energy('plane')/total,rms,peaks


def plot(folder):
    data = rows(folder/'seam_planes.csv')
    ink,muted,blue,gold = '#182e44','#526779','#265c83','#efbf6f'
    fig,(a,b) = plt.subplots(1,2,figsize=(11,6.5),gridspec_kw={'width_ratios':[1,1.03]})
    fig.subplots_adjust(left=.21,right=.965,bottom=.14,top=.82,wspace=.16)
    for ax in (a,b):
        ax.set_ylim(13.65,-.72)
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,labelcolor=muted,pad=6)
        ax.spines[:].set_visible(False)
        for row in (2.95,6.55,10.15):
            ax.axhline(row,color='#dce5eb',lw=.8)
    a.set_xlim(0,125)
    a.set_xticks([0,25,50,75,100],['0%','25%','50%','75%','100%'])
    b.set_xscale('log')
    b.set_xlim(.35,37)
    b.set_xticks([.5,1,2,5,10,20],['0.5','1','2','5','10','20'])
    b.tick_params(which='minor',bottom=False)
    b.grid(axis='x',color='#e6edf1',lw=.8)
    for ax,title in zip((a,b),('Share of squared error at ties','Maximum relative derivative error')):
        ax.text(0,1.16,title,transform=ax.transAxes,color=ink,weight='bold',size=12)
    handles = [Patch(color=blue,label='Plane mismatch'),Patch(color=gold,label='Within plane')]
    points = [Line2D([],[],marker=m,ls='',color=c,label=t) for _,t,m,c in PEAKS]
    for ax,h in zip((a,b),(handles,points)):
        ax.legend(handles=h,ncol=len(h),loc='lower left',bbox_to_anchor=(0,1.035),
                  handlelength=1,frameon=False,borderaxespad=0,columnspacing=1,fontsize=9)
    a.text(113,-.88,'RMS',color=muted,size=9,weight='bold',ha='center')
    for group,(key,label) in enumerate(CASES):
        start = group*3.6
        a.text(-63,start+1,label,va='center',ha='left',weight='bold',color=ink,fontsize=10)
        for j,tag in enumerate(('base','admit','preserve')):
            y = start+j
            pct,rms,peaks = aggregate(data,key,tag)
            a.text(-4,y,tag,va='center',ha='right',color=muted,fontsize=10)
            a.barh(y,pct,height=.66,color=blue)
            a.barh(y,100-pct,left=pct,height=.66,color=gold)
            a.text(3,y,f'{pct:.1f}%',va='center',color='white',fontsize=9)
            a.text(113,y,f'{rms:.3f}',ha='center',va='center',color=ink,fontsize=9)
            for idx,((_,_,marker,color),peak) in enumerate(zip(PEAKS,peaks)):
                b.scatter(peak,y+(idx-1)*.23,s=36,marker=marker,color=color,zorder=3,
                          edgecolor='white',linewidth=.5)
            b.text(max(peaks)*1.1,y,f'{max(peaks):.2f}',va='center',color=ink,fontsize=9)
    fig.text(.035,.043,'KS uses all three splits. Lorenz uses the two new seed groups. '
             'Shared endpoints are covered by both switching charts.',color=muted,fontsize=9)
    fig.savefig(folder/'seam_planes.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
