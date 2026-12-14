"""Plot per-seed changes of reference and the two-dimensional transfer checks."""
from statistics import mean
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Rectangle

from report import HERE,rows


INK,SLATE,ORANGE,TEAL = '#132c42','#48627b','#ba4525','#08776e'


def stability(root):
    traces = rows(root/'surface_path.csv')
    stats = rows(root/'surface_normal.csv')
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11.7,4.85))
    fig.subplots_adjust(top=.72,bottom=.25,right=.975,left=.078,wspace=.58)
    fig.text(.035,.91,'LO    /    Which turn is closest?',fontsize=16,weight='semibold',color=INK)
    (m,n), = {(int(r['index_gap']),int(r['n'])) for r in traces}
    fig.text(.035,.84,f'The nearest sampled point and the projection onto the path differ by over eight sample intervals for {m:,} of {n:,} frames.',
             color=SLATE,fontsize=10)
    for a,title in [(ax,'Large shifts along the test displacement'),(bx,'Normal response relative to tangent')]:
        a.set_title(title,fontsize=11.3,color=INK,pad=10,weight='semibold',loc='left')
        a.spines[:].set_visible(False)
        a.tick_params(labelsize=9,length=0,pad=5,colors=SLATE)
    for key,text,col in [('sample','Nearest sample',ORANGE),('segment','Nearest segment',TEAL)]:
        batch = [r for r in traces if r['tag'].startswith('wideP/') and r['anchor']==key]
        values = sorted(set(float(r['fraction']) for r in batch))
        rates = [mean(100*int(r['over_8'])/int(r['n']) for r in batch if float(r['fraction'])==t)
                 for t in values]
        ax.plot(values,rates,color=col,marker='o',lw=2,ms=5)
        ax.text(.977,rates[-1]+3.4,text,ha='right',color=col,fontsize=9.5)
    ax.set_xlim(.22,1.03)
    ax.set_ylim(-3,65)
    ax.set_xticks([.25,.5,.75,1.],['25%','50%','75%','100%'])
    ax.set_yticks([0,20,40,60],['0%','20%','40%','60%'])
    ax.grid(axis='y',color='#e5ebf0')
    ax.set_axisbelow(True)
    ax.set_xlabel('Fraction of the distance to the test point',fontsize=9.5,labelpad=10,color=SLATE)
    labels = [('native','Original fit'),('joint','Extended fit'),('trainP','256 patches'),
              ('wideP','512 patches'),('directK','Curve fit')]
    for j,(key,label) in enumerate(labels):
        v = [float(r['ratio_median']) for r in stats if r['anchor']=='segment' and r['mode']==key]
        color = ORANGE if j<2 else TEAL
        bx.plot([min(v),max(v)],[4-j,4-j],color=color,alpha=.6,lw=2.2)
        bx.scatter(v,[4-j]*3,color=color,marker='o',s=26,zorder=4)
        bx.text(max(v)*2,4-j,f'{np.median(v):.2g}',va='center',fontsize=9,color=color)
    bx.set_xscale('log')
    bx.set_xlim(.002,2.e6)
    bx.set_ylim(-.55,4.55)
    bx.axvline(1,color=SLATE,lw=1,ls='--')
    bx.set_yticks(range(5),[s[1] for s in labels[::-1]])
    bx.set_xticks([.01,1,100,10000,1.e6])
    bx.grid(axis='x',color='#e5ebf0')
    bx.set_xlabel('Median per seed on the nearest segment',fontsize=9.5,labelpad=6,color=SLATE)
    fig.text(.035,.045,'Left    512 patches, three seeds. A large shift exceeds eight local coordinate steps.        Right    Each dot is one seed.',
             color=SLATE,fontsize=9.3)
    fig.savefig(root/'surface_normal.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


def transfer(root):
    mesh = rows(root/'surface_mesh.csv')
    scores = {r['tag']:r for r in rows(root/'surface_scores.csv') if r['split']=='test'}
    labels = ['Iterative    256    graph    4','Iterative    256    input     4',
              'Iterative    512    graph    4','PCA          512    graph    4',
              'PCA          512    graph    2','PCA          512    input     4']
    order = ['trainP/l4','trainP/a4','wideP/l4','frameP/l4','degreeP/l2','orthP/a4']
    names = ['sphere','torus','mobius','klein']
    fig,axes = plt.subplots(1,3,figsize=(13,5.45))
    fig.subplots_adjust(left=.212,right=.98,top=.714,bottom=.216,wspace=.064)
    fig.text(.035,.92,'Transfer to two-dimensional manifolds',color=INK,fontsize=16,weight='semibold')
    fig.text(.035,.847,'Each row uses one configuration on every surface. The last two columns of checks test different properties.',
             color=SLATE,fontsize=10.5)
    fig.text(.034,.754,'Frame  /  patches  /  field  /  degree',fontsize=9.2,color=SLATE)
    for k,(ax,title) in enumerate(zip(axes,['Hard NRMSE','Valid PL disks in U','Failed tangent tests in U'])):
        ax.set_title(title,loc='left',pad=13,fontsize=11.3,color=INK,weight='semibold')
        ax.spines[:].set_visible(False)
        ax.set_xlim(0,4)
        ax.set_ylim(0,6)
        ax.set_xticks(np.arange(4)+.5,['Sphere','Torus','Möbius','Klein'])
        ax.xaxis.tick_top()
        ax.set_yticks(5.5-np.arange(6),labels if k==0 else ['']*6)
        if k==0:
            for t in ax.get_yticklabels():
                t.set_fontfamily('DejaVu Sans Mono')
        ax.tick_params(length=0,labelsize=9,pad=5,colors=SLATE)
        for j,key in enumerate(order):
            a,c = key.split('/')
            for i,name in enumerate(names):
                tag = f'{a}/{name}1{c}'
                r, = [v for v in mesh if v['tag']==tag]
                err = float(scores[tag]['hard'])
                valid,total,bad = map(int,[r['U'],r['K'],r['domain_bad']])
                label = [f'{err:.4f}',f'{valid} / {total}',f'{bad:,}'][k]
                intensity = [np.clip((np.log10(err)+4)/4,0,1),1-valid/total,
                             np.log10(bad+1)/4.5][k]
                good = (k==1 and valid==total) or (k==2 and bad==0)
                end = np.array(to_rgb(TEAL if good else ORANGE))
                level = .78 if good else min(1.,intensity)
                ax.add_patch(Rectangle((i,5-j),1,1,facecolor=(1-level)*np.array(to_rgb('#f3f5f6'))+level*end,
                                       ec='white',lw=1.5))
                ax.text(i+.5,5.5-j,label,va='center',ha='center',color='white' if level>.58 else INK,fontsize=10)
    fig.text(.035,.116,'The middle panel uses the 96 × 96 triangulation. The right panel counts candidate chart–point pairs with tangent residual norm ≥ 1.',
             color=SLATE,fontsize=9.5)
    fig.text(.035,.059,'Teal marks a full pass on the sampled check. A finite mesh cannot certify a continuous atlas.',color=SLATE,fontsize=9.5)
    fig.savefig(root/'surface_transfer.png',dpi=150,bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    stability(HERE/'results')
    transfer(HERE/'results')
