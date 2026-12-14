"""Collision geometry, actual transfers and outcomes on held-out trajectories."""
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


CASES = ('ks','l8','l23')
NAMES = ('KS','Lorenz K8','Lorenz K23')
INK,BLUE,RED,PALE = '#172f42','#12776e','#bd4e29','#b3c5cf'


def plot(folder):
    def load(name):
        return rows(folder/f'rank_{name}.csv')

    def select(data,case,**fields):
        return [r for r in data if r['case']==case and
                (case!='ks' or r.get('split','bursts')=='bursts') and
                all(r[key]==value for key,value in fields.items())]

    geo,transfer,data = map(load,('geometry','transfer','swap'))
    fig = plt.figure(figsize=(12,7.2))
    grid = fig.add_gridspec(2,6,left=.116,right=.982,bottom=.077,top=.91,
                            wspace=.45,hspace=.57,height_ratios=(.8,1.5))
    y = np.arange(3)[::-1]
    for i in range(2):
        ax = fig.add_subplot(grid[0,i*3:i*3+3])
        ax.set_yticks(y,NAMES if not i else [])
        ax.set_xlim(0,1.12)
        ax.set_ylim(-.48,2.48)
        ax.set_xticks([0,.25,.5,.75,1],['0','0.25','0.5','0.75','1'])
        ax.grid(axis='x',color='#dee7eb')
        ax.set_axisbelow(True)
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,colors=INK,pad=5)
        if i==0:
            ax.set_title('A    Extra residual at matched distances',loc='left',
                         fontweight='bold',color=INK,pad=17)
            for side,color,dy,label in [('case',RED,.12,'Collision'),('control',BLUE,-.12,'Control')]:
                values = [mean(float(r['extra']) for r in select(geo,c,side=side,k='16',group='matched'))
                          for c in CASES]
                ax.barh(y+dy,values,height=.19,color=color,label=label)
                for v,j in zip(values,y):
                    ax.text(v+.016,j+dy,f'{v:.3f}',va='center',fontsize=9,color=color)
        else:
            ax.set_title('B    Fraction of requested transfers',loc='left',
                         fontweight='bold',color=INK,pad=17)
            for field,color,dy,label in [('ready',BLUE,.12,'Reconstructed'),('accepted',RED,-.12,'Reconstructed and separated')]:
                part = [select(transfer,c,tag='high',subset='high')[0] for c in CASES]
                values = [int(r[field])/int(r['n']) for r in part]
                ax.barh(y+dy,values,height=.19,color=color,label=label)
                for v,j in zip(values,y):
                    ax.text(v+.016,j+dy,f'{v:.2%}',va='center',fontsize=9,color=color)
        ax.legend(loc='upper left',frameon=False,ncol=2,bbox_to_anchor=(-.02,-.16),fontsize=9)

    tags = ['start','experts','gate','temperature','high','random','low']
    labels = ['Original','Experts only','Gate only','Temp. only','High','Random','Low']
    for i,(name,title) in enumerate([('roots','C    Intersections'),('seam','D    Failed directions'),
                                     ('uncovered','E    Uncovered frames')]):
        ax = fig.add_subplot(grid[1,i*2:i*2+2])
        ax.set_title(title,loc='left',color=INK,fontweight='bold',pad=16)
        ax.set_xlim(0,3)
        ax.set_ylim(len(tags)-.36,-1.28)
        ax.set_yticks(range(len(tags)),labels if not i else [])
        ax.tick_params(length=0,colors=INK,pad=6)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        for j,c in enumerate(CASES):
            ax.text(j+.5,-.87,NAMES[j],ha='center',color=INK,fontsize=9,fontweight='bold')
            def value(tag):
                a = select(data,c,tag=tag)
                def total(k):
                    return sum(int(r[k]) for r in a)
                if name=='roots':
                    return total('active' if c=='ks' else 'continuous')
                if name=='seam':
                    return total('failed')/(2*total('valid'))
                return total(name)
            v = [value(t) for t in tags]
            for row,x in enumerate(v):
                color = PALE if row==0 or x==v[0] else BLUE if x<v[0] else RED
                ax.barh(row,.91*x/max(v),left=j+.045,height=.8,color=color,alpha=.23)
                label = f'{x:.2%}' if name=='seam' else f'{x:,}'
                ax.text(j+.5,row,label,ha='center',va='center',fontsize=10,color=INK,
                        fontweight='bold' if row in (0,4) else 'normal')
    fig.text(.116,.027,'C–E   Teal = lower than original, orange = higher. Bars scale within each column.  '
             'KS test bursts and eight Lorenz initializations.',color=INK,fontsize=9)
    fig.savefig(folder/'rank_comparison.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
