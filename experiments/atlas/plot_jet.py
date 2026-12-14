"""Compare observed-frame crossing proposals after hiding every other observation."""
import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


def rates(data,case,method,parts):
    picked = [r for r in data if r['case']==case and r['split']!='bursts' and
              r['method']==method and int(r['parts'])==parts and int(r['stride'])==2]
    def total(field):
        return sum(int(r[field]) for r in picked)
    return 100*total('matched')/total('estimated'),100*total('matched')/total('gold')


def plot(folder):
    data = rows(folder/'jet_detector.csv')
    cases = ('ks','ksd','l8','l23')
    shades = ('#526982','#117e84','#995121')
    ink,muted,line = '#182f43','#475d70','#d3dfe7'
    fig = plt.figure(figsize=(11.4,5.45))
    def text(x,y,s,size=11,color=ink,bold=False):
        fig.text(x,y,s,fontsize=size,color=color,weight='bold' if bold else 'normal',
                 va='center',ha='left')
    text(.043,.921,'Finding chart crossings with half the frames withheld',17,bold=True)
    text(.043,.837,'The detector sees only even frames. Both panels compare the same time-edge pairs.',11,muted)
    methods = [('line',1,'Straight chord','o'),('quintic',16,'Quintic, 16 subintervals','s'),
               ('polished',16,'Quintic + Newton','D')]
    axes = [fig.add_axes([a,.266,.339,.408]) for a in (.151,.606)]
    text(.151,.735,'Share of proposals matched',12,bold=True)
    text(.606,.735,'Share of reference pairs found',12,bold=True)
    for j,ax in enumerate(axes):
        for n,((method,steps,label,marker),shade) in enumerate(zip(methods,shades)):
            x = [rates(data,c,method,steps)[j] for c in cases]
            y = np.arange(4)+(n-1)*.205
            ax.scatter(x,y,s=44,edgecolors='none',marker=marker,color=shade,label=label,zorder=4)
        ax.set_xlim(-2,102)
        ax.set_xticks(range(0,101,20),[str(x)+'%' for x in range(0,101,20)])
        ax.set_ylim(3.55,-.55)
        ax.set_yticks(range(4),['KS A','KS B','Lorenz K8','Lorenz K23'],fontsize=10)
        ax.tick_params(axis='y',colors=ink,length=0,pad=7)
        ax.tick_params(axis='x',colors=muted,length=0,pad=6,labelsize=9)
        for edge in ax.spines.values():
            edge.set_color(line)
        ax.grid(axis='x',linewidth=.75,color='#deeaef')
        for y in [.5,1.5,2.5]:
            ax.axhline(y,color='#e4ebf1',linewidth=.85)
    fig.legend(*axes[0].get_legend_handles_labels(),loc='center',bbox_to_anchor=(.515,.129),
               ncol=3,frameon=False,fontsize=10.5,handletextpad=.25,columnspacing=2,labelcolor=ink)
    text(.043,.046,'References use all KS validation frames with Hermite interpolation and dense Lorenz integration for two sets of initial states.',9.5,muted)
    fig.savefig(folder/'jet_detection.png',dpi=175)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
