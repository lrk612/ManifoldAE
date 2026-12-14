"""Show fixed-pair recovery separately from the cost at the gate's own switches."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from report import HERE,rows


def plot(folder):
    roots = rows(folder/'receiver_roots.csv')
    scores = rows(folder/'receiver_scores.csv')
    domains = [r for r in rows(folder/'receiver_components.csv')
               if r['role']=='support' and r['degree']=='8']
    ink,muted,rule = '#132d42','#506576','#dbe5eb'
    teal,red,grey = '#00766e','#b04825','#e6eef3'
    fig = plt.figure(figsize=(12,7.3),facecolor='white')
    ax = fig.add_axes([0.,0.,1.,1.])
    ax.set(xlim=(0,1200),ylim=(0,730))
    ax.axis('off')

    def count(data,case,tag,key):
        return sum(int(r[key]) for r in data if r['case']==case and r['tag']==tag
                   and r['split'] not in ('standard','train'))

    def text(x,y,s,size=11,color=ink,bold=False,align='left'):
        ax.text(x,y,s,fontsize=size,color=color,ha=align,va='center',
                fontweight='bold' if bold else 'regular')

    text(38,691,'A new receiver can fit a point without taking it over',18,bold=True)
    text(38,652,'KS crossings that originally had no accurate alternative in any other chart',12,muted)
    for x,c,s in [(38,teal,'Transferred successfully'),(352,'#a5cfc9','Available but unused or inaccurate'),
                  (763,grey,'Still no substitute')]:
        ax.add_patch(Rectangle((x,607),15,15,facecolor=c))
        text(x+23,614,s,10)
    for i,(case,lab) in enumerate([('ks','KS A'),('ksd','KS B')]):
        y = 569-48*i
        n = count(roots,case,'base','never')
        learned,resolved = [count(roots,case,'teach',k) for k in ('learned','resolved')]
        text(38,y,lab,12,bold=True)
        x = 124
        for a,c in zip((resolved,learned-resolved,n-learned),(teal,'#a5cfc9',grey)):
            w = 650*a/n
            ax.add_patch(Rectangle((x,y-15),w,30,facecolor=c))
            text(x+w/2,y,str(a),10,'white' if c==teal else ink,True,'center')
            x += w
        text(812,y,f'{learned}/{n} gained a substitute',10.5,muted)
        text(1020,y,f'{resolved}/{n} transferred',10.5,teal,True)
    text(38,455,'All detected crossings and visible handoffs on held-out trajectories',14,bold=True)
    methods = [('base','Base'),('signed','Gate only'),('teach','Gate + inverse')]
    for x,lab in [(38,'System'),(268,'Same-chart crossings'),(610,'Failed handoffs'),(983,'Secant violations per million')]:
        text(x,410,lab,11,muted,True,'left' if x==38 else 'center')
    for x in (268,610,983):
        for pos,(_,title) in zip((x-103,x,x+112),methods):
            text(pos,384,title,9.2,muted,False,'center')
    for i,(case,label) in enumerate([('ks','KS A'),('ksd','KS B'),('l8','Lorenz K8'),('l23','Lorenz K23')]):
        y = 337-i*63
        ax.plot([38,1162],[y+31]*2,color=rule,lw=.9)
        text(38,y,label,11.5,bold=True)
        for offset,(tag,_) in zip((-103,0,112),methods):
            a = count(roots,case,tag,'inside')
            b,c,d = [count(scores,case,tag,k) for k in ('tie_fail','tie','secants')]
            rate = 1.e6*d/count(domains,case,tag,'pairs')
            now = (a,b/c,rate)
            if tag=='base':
                ref = now
            rate_text = f'{rate:,.0f}' if rate>=10 else f'{rate:.2f}'
            for x,z,z0,s in zip((268,610,983),now,ref,(str(a),f'{b/c:.1%}',rate_text)):
                tone = ink if z==z0 else teal if z<z0 else red
                text(x+offset,y+(8 if x!=268 else 0),s,11.5,tone,True,'center')
            text(610+offset,y-12,f'{b:,}/{c:,}',8.6,muted,False,'center')
            text(983+offset,y-12,f'{d:,} pairs',8.6,muted,False,'center')
    ax.plot([38,1162],[116]*2,color=rule,lw=.9)
    text(38,90,'Both variants use signed routing. Transfer requires removing the original collision and accurate winners on both sides.',10,muted)
    text(38,60,'Each gate defines its own handoffs. Secants include all distinct held-out pairs in each chart. Domain sizes can change.',10,muted)
    text(38,30,'KS uses interpolated perturbation runs. Lorenz uses two held-out sets with continuous ODE verification. All codes are 2D.',10,muted)
    fig.savefig(folder/'receiver.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
