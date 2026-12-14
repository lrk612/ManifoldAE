"""Frozen routing study. Bars count distinct roots per chart and trajectory pair."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from report import HERE,rows


def plot(folder):
    gates = rows(folder/'arc_gates.csv')
    scores = rows(folder/'arc_scores.csv')
    names = [('l8','Lorenz   K8'),('l23','Lorenz   K23'),('ks','KS   A'),('ksd','KS   B')]
    ink,muted = '#152e44','#51697b'
    colors = ['#283f55','#d99046','#00867f']
    line = '#dfe6ec'
    fig = plt.figure(figsize=(12.4,6.6),facecolor='white')
    ax = fig.add_axes([0.,0.,1.,1.])
    ax.set(xlim=(0,1240),ylim=(0,660))
    ax.axis('off')
    def text(x,y,s,size=11,color=ink,bold=False,align='left'):
        ax.text(x,y,s,fontsize=size,color=color,ha=align,va='center',fontweight='bold' if bold else 'regular')
    text(42,618,'Changing the gate with fixed two-dimensional charts',18,bold=True)
    text(42,578,'Potential to reassign the original crossings with a maximum score change of 2',12,muted)
    for x,c,label in zip((42,330,632),colors,('No accurate substitute','Outside the score budget','Within budget at a point')):
        ax.add_patch(Rectangle((x,535),14,14,facecolor=c))
        text(x+22,542,label,10)
    text(43,486,'System',11,muted,True)
    text(210,486,'Original crossings',11,muted,True)
    text(782,486,'Crossings after routing',11,muted,True,'center')
    text(1085,486,'Failed handoffs',11,muted,True,'center')
    for x,labels in [(782,('Base','Guard','Slope')),(1085,('Base','Guard','Slope'))]:
        for pos,label in zip((x-88,x,x+88),labels):
            text(pos,457,label,10,muted,False,'center')
    for i,(case,label) in enumerate(names):
        y = 403-84*i
        ax.plot([42,1205],[y+40]*2,color=line,lw=.9)
        splits = ('bursts',) if case.startswith('k') else ('20270530','20270606')
        def count(data,tag,key):
            return sum(int(r[key]) for r in data if r['case']==case and r['split'] in splits and r['tag']==tag)
        text(43,y+3,label,12,bold=True)
        n,bad,unfit = [count(gates,'guard',field) for field in ('n','never','unfit')]
        start = 210.
        for amount,c in zip((bad,unfit-bad,n-unfit),colors):
            width = 410*amount/n
            ax.add_patch(Rectangle((start,y-13),width,32,facecolor=c))
            if width>30:
                text(start+width/2,y+3,str(amount),10,'white' if c!=colors[1] else ink,True,'center')
            elif width>0:
                text(start+width/2,y+28,str(amount),9,c,True,'center')
            start += width
        for ix,tag in enumerate(('base','guard','slope')):
            x = 694+ix*88
            value = count(gates,tag,'inside')
            failed = count(scores,tag,'tie_fail')
            ties = count(scores,tag,'tie')
            rate = failed/ties
            before = count(scores,'base','tie_fail')/count(scores,'base','tie')
            text(x,y+4,str(value),13,ink if not ix else colors[2],True,'center')
            tone = ink if not ix else ('#ab4829' if rate>before else colors[2])
            text(x+303,y+11,f'{rate:.1%}',11.5,tone,True,'center')
            text(x+303,y-11,f'{failed}/{ties}',8.3,muted,False,'center')
    ax.plot([42,1205],[109]*2,color=line,lw=.9)
    text(42,76,'Lorenz uses ODE verification on two held-out initial-condition sets. KS uses Hermite interpolation of perturbed runs.',10,muted)
    text(42,49,'A substitute must reconstruct one side within 0.05. Pointwise feasibility does not guarantee a continuous reassignment.',10,muted)
    text(42,23,'Handoffs are evaluated at each gate’s own visible switches. Counts include both directions.',10,muted)
    fig.savefig(folder/'arc_gate.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
