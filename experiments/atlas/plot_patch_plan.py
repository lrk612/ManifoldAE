"""Visualize grouped finite cover bounds under identical geometry and sample grids."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from report import HERE,rows
from segment_report import CASES


def plot(folder):
    data = rows(folder/'patch_plan_split.csv')
    ink,gray,teal,orange = '#162f46','#486275','#057b72','#bf5a25'
    fig = plt.figure(figsize=(12,7.65),facecolor='white')
    fig.text(.052,.93,'How many time edges must be left out?',weight='bold',fontsize=19,color=ink)
    fig.text(.052,.878,'Minimum under sampled reconstruction and chart-conflict constraints. Each panel uses a fixed set of edges.',
             fontsize=11.1,color=gray)
    fig.legend(handles=[Line2D([0],[0],lw=3,color=c,marker='o',label=t)
                        for c,t in [(orange,'Score gap below 7.48'),(teal,'No score restriction')]],
               ncol=2,bbox_to_anchor=(.045,.85),loc='upper left',frameon=False,fontsize=10.7,labelcolor=ink)
    for j,(case,name) in enumerate(zip(CASES,('KS A','KS B','Lorenz K8','Lorenz K23'))):
        sub = {(r['tag'],int(r['parts'])):r for r in data if r['case']==case}
        if len(sub)!=8 or any(r['optimal']!='1' for r in sub.values()):
            raise ValueError('The figure requires proven discrete optima.')
        total = int(sub['bounded',1]['parents'])
        x,y = .077+.48*(j%2),.513-.358*(j//2)
        ax = fig.add_axes([x,y,.382,.194])
        fig.text(x,y+.225,f'{name}    /    {total:,} edges',weight='bold',fontsize=12,color=ink)
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#e4ebef',lw=.8)
        ax.tick_params(length=0,labelcolor=gray,labelsize=9.5,pad=7)
        ax.set_xlim(-.23,3.35)
        ax.set_xticks(range(4),['1 segment','4','16','Pointwise'])
        maximum = int(sub['bounded',1]['dropped'])
        ax.set_ylim(-maximum*.18,maximum*1.16)
        for i,(tag,color) in enumerate([('bounded',orange),('unbounded',teal)]):
            ys = [int(sub[tag,n]['dropped']) for n in (1,4,16,0)]
            ax.plot(range(4),ys,marker='o',lw=2.2,ms=6,color=color)
            for k,v in enumerate(ys):
                ax.annotate(str(v),(k,v),xytext=(0,7 if not i else -15),textcoords='offset points',
                            ha='center',fontsize=10.4,weight='bold',color=color)
    fig.text(.052,.042,'Pointwise lets each crossing endpoint choose its own chart. The unit of counting remains the original time edge.',
             fontsize=10.3,color=gray)
    fig.savefig(folder/'patch_plan_split.png',dpi=152)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
