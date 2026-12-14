"""Normal response bounds and paired tangent errors on held-out meshes."""
import math
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

from plot_surface import INK,SLATE,ORANGE,TEAL
from report import HERE,NAMES,rows


METHODS = [('normal_cov','Normal directions · fixed encoder','#466caa','o'),
           ('raw_safe','Screened coordinate update',TEAL,'D'),
           ('noise_cov','All directions · fixed encoder',ORANGE,'^')]
LABELS = ('Circle','Sphere','Torus','Möbius','Klein')
SEEDS = ('1','4','5')


def paired(path):
    records = rows(path)
    data = {(r['name'],r['seed'],r['tag']):r for r in records}
    if len(data)!=len(records):
        raise ValueError('Duplicate mesh comparison.')
    for i,name in enumerate(NAMES):
        for j,seed in enumerate(SEEDS):
            base = data[name,seed,'base']
            if int(base['n'])!=4096 or not 0<=float(base['lower_rms'])<=float(base['normal_rms']):
                raise ValueError('Unexpected mesh size or normal bound.')
            ratios = []
            for tag,*_ in METHODS:
                row = data[name,seed,tag]
                if any(row[k]!=base[k] for k in ('K','d','n','sites','overlap','test_pairs')):
                    raise ValueError('Unpaired chart domains.')
                ratios.append([100*float(row[k])/float(base[k]) for k in ('normal_rms','tangent_rms')])
            yield i,j,base,ratios


def plot(dest):
    fig = plt.figure(figsize=(14.5,8.55),facecolor='white')
    fig.text(.032,.941,'Normal sensitivity and tangent error on held-out meshes',
             fontsize=18,weight='semibold',color=INK)
    fig.text(.033,.897,'4,096 points per mesh. Each row compares the same gate and seed. '
             'RMS values count each active chart at a point separately.',fontsize=11,color=SLATE)
    handles = [Line2D([],[],marker=marker,color=color,lw=0,ms=7,label=label)
               for _,label,color,marker in METHODS]
    handles.append(Line2D([],[],color=SLATE,lw=1.3,ls='--',label='Base = 100%'))
    fig.legend(handles=handles,ncol=4,loc='center left',bbox_to_anchor=(.024,.849),
               frameon=False,columnspacing=2.6,handletextpad=.5,fontsize=10.8,labelcolor=INK)

    left = fig.add_axes([.032,.174,.34,.577])
    normal = fig.add_axes([.403,.174,.251,.577])
    tangent = fig.add_axes([.698,.174,.268,.577])
    axes = (left,normal,tangent)
    titles = ('A    Base normal response','B    Normal response','C    Tangent error')
    for ax,title in zip(axes,titles):
        ax.set_ylim(-.5,14.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.set_title(title,loc='left',weight='semibold',fontsize=12.4,color=INK,pad=28)
        for k in range(6):
            ax.axhline(3*k-.5,color='#cddae2',lw=.85,clip_on=False)
        for k in (1,3):
            ax.axhspan(3*k-.5,3*k+2.5,color='#f5f8fa',lw=0,zorder=-2)
    left.set_xlim(0,1)
    left.set_xticks([])
    cols = (.255,.492,.68,.974)
    for x,title in zip((0,*cols),('System','Seed','Lower bound','RMS','Bound / RMS')):
        left.text(x,14.91,title,ha='left' if x==0 else 'right',color=SLATE,fontsize=10)
    tangent.set_xscale('log')
    tangent.minorticks_off()
    for ax,limits,ticks in [(normal,(-1,106),(0,25,50,75,100)),
                            (tangent,(18,650),(20,50,100,200,500))]:
        ax.set_xlim(*limits)
        ax.set_xticks(ticks,[f'{k}%' for k in ticks])
        ax.xaxis.tick_top()
        ax.tick_params(length=0,pad=6,labelsize=10,colors=SLATE)
        ax.grid(axis='x',lw=.72,color='#dce5eb')
        ax.axvline(100,ls='--',color=SLATE,lw=1.2)
        ax.set_axisbelow(True)

    for i,j,base,ratios in paired(dest/'direction_mesh.csv'):
        y = 14-3*i-j
        if j==1:
            left.text(0,y,LABELS[i],va='center',color=INK,weight='semibold',fontsize=11)
        low,obs = (float(base[k]) for k in ('lower_rms','normal_rms'))
        for x,v in zip(cols,(SEEDS[j],f'{low:.4f}',f'{obs:.4f}',f'{100*low/obs:.1f}%')):
            left.text(x,y,v,fontsize=10.1,va='center',ha='right',color=SLATE if x==cols[0] else INK)
        for col,ax in enumerate((normal,tangent)):
            for k,(_,_,color,marker) in enumerate(METHODS):
                v = ratios[k][col]
                if not math.isfinite(v) or not ax.get_xlim()[0]<v<ax.get_xlim()[1]:
                    raise ValueError('Value outside plotting range.')
                ax.plot(v,y+.259*(1-k),marker=marker,ms=5.3,color=color,mew=0,zorder=4)
        normal.text(ratios[1][0]+3,y,f'{ratios[1][0]:.1f}%',va='center',
                    fontsize=9.1,color=TEAL)
    for ax,caption in [(normal,'RMS relative to base   ·   linear scale'),(tangent,'RMS relative to base   ·   log scale')]:
        ax.set_xlabel(caption,color=SLATE,fontsize=10,labelpad=10)

    fig.text(.032,.081,r'For encoder and decoder Jacobians $J$ and $B$, let $Q$ be an orthonormal tangent frame, '
             r'$P=I-QQ^\top$ and $E=BJQ-Q$. Tangent error is $\|E\|_F$.',
             fontsize=10.4,color=SLATE)
    fig.text(.032,.037,r'Pointwise normal response $\|BJP\|_F \geq (1-\|E\|_2)_+\,\|(JQ)^{-1}JP\|_F$. '
             'Panel A takes RMS on each side. Updating coordinates changes the bound.',
             fontsize=10.4,color=SLATE)
    fig.savefig(dest/'direction.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
