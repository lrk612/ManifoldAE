"""Compare how much freedom to move a boundary transfers to unseen trajectories."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from report import HERE,rows
from segment_report import CASES,LORENZ,FRESH,indexed


TAGS = ('penalty','ordered','tie','release','refit')
LABELS = ('Loss only','All overlaps','Ties only','Exclusion only','After calibration')


def values(folder):
    tables = {name:rows(folder/f'ribbon_{name}.csv') for name in ('paths','refit','roots','contact')}
    for case in CASES:
        parts = ('bursts',) if case.startswith('k') else LORENZ+FRESH
        def selected(name):
            return [r for r in tables[name] if r['case']==case]
        fit = indexed(selected('paths'),('tag',),[(tag,) for tag in TAGS[:4]])
        fit['refit',], = selected('refit')
        def total(name,tag,key):
            sub = [r for r in selected(name) if r['tag']==tag and r['split'] in parts]
            if len(sub)!=len(parts):
                raise ValueError('Missing observations.')
            return sum(int(r[key]) for r in sub)
        def rate(t):
            return 50.*total('contact',t,'failed')/total('contact',t,'valid')
        old = total('roots','normal','active')
        training = sum(int(fit['ordered',][k])*sign for k,sign in
                       [('live',1),('added',-1),('removed',1)])
        yield [(int(fit[t,]['live'])-training,total('roots',t,'active')-old,
                rate(t)-rate('normal')) for t in TAGS]


def plot(folder):
    data = list(values(folder))
    ink,gray,teal,orange = '#112d45','#4a657a','#066c68','#a93c1f'
    fig = plt.figure(figsize=(13.5,6.15),facecolor='white')
    fig.text(.035,.897,'What happens when the gate can move an existing overlap?',
             color=ink,fontsize=18.5,weight='bold')
    fig.text(.035,.823,'Changes from the same reference gate. Negative values indicate fewer collisions or a lower switch failure rate.',
             fontsize=11.4,color=gray)
    for i,title in enumerate(('Training collisions','Held-out collisions','Failed directions (pp)')):
        x = .169+i*.275
        fig.text(x,.721,title,fontsize=12.4,color=ink,weight='bold')
        ax = fig.add_axes([x,.204,.245,.435])
        ax.set_ylim(len(TAGS)-.5,-.5)
        ax.set_xlim(-.5,len(data)-.5)
        ax.set_xticks(range(4),['KS A','KS B','L8','L23'])
        ax.set_yticks(range(len(TAGS)),LABELS if not i else ['']*len(TAGS))
        ax.xaxis.tick_top()
        ax.tick_params(length=0,labelsize=10.6,labelcolor=gray,pad=6)
        ax.spines[:].set_visible(False)
        upper = max(abs(row[i]) for block in data for row in block) or 1.
        for col,block in enumerate(data):
            for line,row in enumerate(block):
                # Do not color a change that rounds to zero at the displayed precision.
                v = 0 if i==2 and abs(row[i])<.005 else row[i]
                color = teal if v<0 else orange
                ax.add_patch(Rectangle((col-.49,line-.48),.98,.96,linewidth=0,
                                        color=color,alpha=.06+.22*(abs(v)/upper)**.5 if v else 0.))
                label = (f'{v:+d}' if i<2 else f'{v:+.2f}') if v else '0'
                ax.text(col,line,label,color=color if v else gray,ha='center',va='center',
                        fontsize=11.2,weight='bold' if v else 'normal')
    fig.text(.035,.105,'KS A and B use test perturbations. L8 and L23 pool four held-out Lorenz initializations. A switch has two directions.',
             color=gray,fontsize=10.5)
    fig.text(.035,.052,'Failure rates are compared in percentage points (pp). Shading is scaled separately within each panel.',
             color=gray,fontsize=10.5)
    fig.savefig(folder/'ribbon_tradeoff.png',dpi=147)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
