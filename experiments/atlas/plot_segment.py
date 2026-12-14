"""Show detected same-chart crossings and failures on independently located switches."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from report import HERE,rows
from segment_report import LORENZ,FRESH


def totals(data,c,splits,tag,field):
    return sum(int(r[field]) for r in data
               if r['case']==c and r['tag']==tag and r['split'] in splits)


def plot(folder):
    tables = [rows(folder/f'segment_{k}.csv') for k in ('contact','scores','roots')]
    groups = [('ks',('val_bursts',),'KS A'),('ksd',('val_bursts',),'KS B'),
              ('l8',LORENZ,'Lorenz K8'),('l23',LORENZ,'Lorenz K23'),
              ('l8',FRESH,'K8 · new starts'),('l23',FRESH,'K23 · new starts')]
    ink,sub = '#132f44','#496277'
    variants = [('base','Base','#607990'),('selected','Full displacement','#c26626'),
                ('normal','Normal correction','#007d73')]
    fig = plt.figure(figsize=(12,6.5),facecolor='white')
    def text(x,y,value,size=11,color=ink,weight='normal'):
        fig.text(x,y,value,color=color,fontsize=size,weight=weight,va='center')
    text(.04,.93,'Switch accuracy and chart injectivity',18,weight='bold')
    text(.04,.866,'Two KS models and two Lorenz models. The last two rows use independent Lorenz starts.',11,sub)
    labels = [Line2D([0],[0],color=c,lw=5,label=t) for _,t,c in variants]
    fig.legend(handles=labels,bbox_to_anchor=(.034,.824),loc='upper left',frameon=False,
               ncol=3,fontsize=10.5,labelcolor=ink,handlelength=1.4,columnspacing=2.2)
    for j,(left,title) in enumerate(zip((.164,.449,.734),
                                       ('Failed switches','Failed shared sites','In-chart crossings'))):
        text(left,.709,title,12,weight='bold')
        ax = fig.add_axes([left,.151,.223,.525])
        ax.set_ylim(5.58,-.58)
        ax.set_yticks(range(6),[s for _,_,s in groups] if not j else [])
        ax.tick_params(axis='both',colors=sub,labelsize=10,length=0,pad=9)
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2e9ed',lw=.8)
        ax.axhline(3.5,color='#b5c7d2',lw=.8)
        maximum = 0.
        for i,(c,splits,_) in enumerate(groups):
            for b,(tag,_,shade) in enumerate(variants):
                get = lambda key:totals(tables[j],c,splits,tag,key)
                if j==0:
                    value = 100*get('failed')/(2*get('valid'))
                elif j==1:
                    value = 100*get('shared_fail')/get('shared')
                else:
                    value = get('inside')
                maximum = max(maximum,value)
                y = i+.235*(b-1)
                ax.barh(y,value,height=.155,color=shade)
                ax.annotate(f'{value:.1f}%' if j<2 else str(value),(value,y),xytext=(4,0),
                            textcoords='offset points',fontsize=9.2,color=ink,va='center')
        ax.set_xlim(0,maximum*1.28)
        ticks = [0,10,20,30] if j<2 else list(range(0,int(maximum)+1,100))
        ax.set_xticks(ticks,[f'{t}%' if j<2 else str(t) for t in ticks])
    text(.04,.049,'Switches use eight subintervals per time step. Each visible tie is checked in both directions.',10,sub)
    fig.savefig(folder/'segment_contact.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
