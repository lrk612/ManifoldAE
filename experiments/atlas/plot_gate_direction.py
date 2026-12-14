"""Pair every decoder direction with the same gate, support sets and observations."""
from statistics import mean

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from report import HERE,rows


LABELS = {'base':'Frozen inverse','residual':'Toward observation',
          'normal':'Gate normal','twice':'Gate normal, twice'}


def summary(dest):
    def read(name):
        return rows(dest/f'gate_direction_{name}.csv')
    overlap,metrics,mesh = (read(key) for key in ('overlap','scores','mesh'))
    for case,name in [('ks','KS 1'),('ksd','KS 2'),('l8','Lorenz K8'),
                      ('l23','Lorenz K23'),('grid','Analytic meshes')]:
        batch = []
        for tag,label in LABELS.items():
            if case=='grid':
                scores = domain = [q for q in mesh if q['tag']==tag]
            else:
                domain = [q for q in overlap if q['case']==case and q['tag']==tag]
                splits = {q['split'] for q in domain}
                scores = [q for q in metrics if q['case']==case and q['tag']==tag and q['split'] in splits]
            count = sum(int(q['ordered_pairs']) for q in domain)
            exits = sum(int(q['outside']) for q in domain)
            error = mean(float(q['soft']) for q in scores)
            worst = max(float(q['roundtrip_max']) for q in domain)
            if len(domain)!=len(scores) or not count:
                raise ValueError('Missing matched evaluation cohort.')
            batch.append((label,count,exits,error,worst))
        if len({q[1] for q in batch})!=1:
            raise ValueError('Different directed sets.')
        yield name,batch


def plot(dest):
    fig = plt.figure(figsize=(12,10),facecolor='white')
    ax = fig.add_axes([0,0,1,1])
    ax.set_xlim(0,1)
    ax.set_ylim(0,1)
    ax.axis('off')
    ink,dim,blue,teal,red = '#102D47','#476177','#33678A','#087B71','#AE412C'
    def text(x,y,s,size=10,color=ink,bold=False,align='left'):
        ax.text(x,y,s,va='center',ha=align,color=color,fontsize=size,
                fontweight='bold' if bold else 'normal')
    text(.035,.956,'Held-out chart transitions',20,ink,True)
    text(.035,.916,'The same gate and encoder are used in all four rows of each cohort. Lower values are better.',11,dim)
    for x,s in zip([.035,.212,.463,.750,.94],['Cohort','Decoder direction','Exits from target','Soft NRMSE','Worst cycle error']):
        text(x,.867,s,10,ink,True,'right' if x>.7 else 'left')
    for j,(name,batch) in enumerate(summary(dest)):
        top = .84-.145*j
        ax.plot([.035,.955],[top,top],color='#B9CCD9',lw=.8)
        text(.035,top-.027,name,11,ink,True)
        text(.035,top-.06,f'{batch[0][1]:,} directed pairs',9,dim)
        longest = max(b[2] for b in batch)
        for i,(label,n,count,error,worst) in enumerate(batch):
            y = top-.027-.031*i
            def color(v,ref):
                return dim if i==0 or abs(v-ref)<=1.e-8 else teal if v<ref else red
            text(.212,y,label,10,ink,i==0)
            shade = color(count,batch[0][2])
            ax.add_patch(Rectangle((.463,y-.006),.113*count/max(1,longest),.012,
                                   color=blue if i==0 else shade,lw=0))
            text(.634,y,f'{count:,}',10,shade,True,'right')
            text(.750,y,f'{error:.6f}',10,color(error,batch[0][3]),False,'right')
            text(.940,y,f'{worst:.4f}',10,color(worst,batch[0][4]),False,'right')
    ax.plot([.035,.955],[.116,.116],color='#B9CCD9',lw=.8)
    text(.035,.087,'Bars are scaled within each cohort. Teal marks a decrease and red an increase relative to the frozen inverse.',9.5,dim)
    text(.035,.060,'Errors use the mean Soft NRMSE and the largest spectral norm of the two-chart round-trip Jacobian minus identity.',9.5,dim)
    text(.035,.033,'KS includes three splits per model. Lorenz uses two fresh seeds per model. The mesh cohort covers five shapes and three seeds.',9.5,dim)
    fig.savefig(dest/'gate_direction.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
