"""Visualize inverse feasibility, gate restrictions, actual roots and switch failures."""
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from report import HERE,rows
from segment_report import CASES,LORENZ,FRESH,indexed


def metrics(folder):
    def fetch(key,case,tags):
        paths = ('bursts',) if case.startswith('k') else LORENZ+FRESH
        items = [r for r in rows(folder/f'reserve_{key}.csv')
                 if r['case']==case and r['split'] in paths and r['tag'] in tags]
        data = indexed(items,('split','tag'),[(s,t) for s in paths for t in tags])
        return lambda m,t:sum(int(data[s,t][m]) for s in paths)
    for case in CASES:
        tags = ('normal','arc','smooth')
        price = fetch('budget',case,tags)
        contact = fetch('contact',case,tags)
        rates = [100.*contact('failed',t)/(2*contact('valid',t)) for t in tags]
        yield ([price('impossible',t) for t in tags[:2]],
               [price('budget',t) for t in tags[:2]],
               [price('kept',t)+price('added',t) for t in tags],rates)


def plot(folder):
    data = list(metrics(folder))
    ink,gray,blue,teal,rust = '#162f46','#536a7c','#58749b','#048476','#bc5425'
    names = ('KS A','KS B','Lorenz K8','Lorenz K23')
    fig,axes = plt.subplots(2,2,figsize=(12.4,8.5))
    fig.subplots_adjust(left=.055,right=.97,bottom=.12,top=.785,wspace=.16,hspace=.53)
    fig.text(.05,.935,'What changes after fitting the receiving charts?',color=ink,
             fontsize=19,weight='bold')
    fig.text(.05,.885,'KS test perturbations and four held-out Lorenz initializations. Each model uses two coordinates per chart.',
             fontsize=11,color=gray)
    for i,(ax,title) in enumerate(zip(axes.flat,(
            'A    No feasible pair at original collisions',
            'B    No feasible pair within the score budget',
            'C    Actual collisions, including newly active ones',
            'D    Failed directions per 100 valid directions'))):
        ax.set_title(title,fontsize=12.5,color=ink,weight='bold',loc='left',pad=14)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,labelcolor=gray,labelsize=10,pad=7)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e6edf1',lw=.8)
        ax.set_xticks(range(4),names)
        ax.set_xlim(-.52,3.52)
        n = len(data[0][i])
        ymax = max(1.,max(max(r[i]) for r in data))
        ax.set_ylim(0.,ymax*1.27)
        for j,row in enumerate(data):
            for k,v in enumerate(row[i]):
                color = (blue,teal,rust)[k]
                x = j+.288*(k-(n-1)/2)
                ax.bar(x,v,.242,color=color)
                label = str(v) if i<3 else f'{v:.1f}'
                ax.annotate(label,(x,v),xytext=(0,4),textcoords='offset points',ha='center',
                            fontsize=9,color=color,weight='bold')
    fig.legend(handles=[Line2D([0],[0],color=c,lw=7,label=name) for name,c in
                        [('Reference',blue),('Paired inverses with arc routing',teal),
                         ('Arc routing with switch calibration',rust)]],
               ncol=3,frameon=False,bbox_to_anchor=(.05,.045),loc='lower left',fontsize=10.8,
               labelcolor=ink,borderaxespad=0.)
    fig.text(.05,.023,'A and B hold the original collision set fixed. Calibration leaves inverse feasibility unchanged.',
             fontsize=10.3,color=gray)
    fig.savefig(folder/'reserve_handoff.png',dpi=154)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
