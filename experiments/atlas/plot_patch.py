"""Display learned scalar chart coordinates in observation order, without realignment."""
from matplotlib import pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
import numpy as np

from report import HERE,rows


def main():
    data = rows(HERE/'results/patch_traces.csv')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#c2cbd2',
                         'text.color':'#172e43','xtick.color':'#51616e','ytick.color':'#51616e'})
    fig = plt.figure(figsize=(11.8,8.3))
    grid = fig.add_gridspec(3,2,left=.08,right=.976,top=.878,bottom=.111,
                            height_ratios=(1,.74,1),hspace=.63,wspace=.21)
    axes = [fig.add_subplot(grid[0,:]),fig.add_subplot(grid[1,:]),
            fig.add_subplot(grid[2,0]),fig.add_subplot(grid[2,1])]
    colors = ('#087e76','#c35927')
    def values(name):
        a = [r for r in data if r['name']==name]
        return np.array([[float(r[k]) for k in ('i','logit0','logit1','z0','z1','hard')] for r in a]).T
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e8ed',lw=.8)
        ax.tick_params(length=0,pad=5)
    for ax in axes[:2]:
        ax.axvspan(6000,8000,color='#e3e9f0',alpha=.68,lw=0)
        ax.axvspan(8000,10000,color='#fae8d8',alpha=.75,lw=0)
        ax.set_xlim(0,10000)
        ax.set_xticks(np.arange(0,10001,2000))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x,pos:f'{x:,.0f}'))
    for i,(ax,key,title) in enumerate(zip([axes[0],*axes[2:]],('lo','circle','cylinder'),
                                        ('LO    /    Full trajectory','Circle    /    One traversal',
                                         'Cylinder    /    Test frames'))):
        x,l0,l1,a,b,err = values(key)
        if key=='circle':
            x = (x+.5)/8192
            ax.set_xlim(0,1)
            ax.set_xlabel('Fraction of a turn',labelpad=6)
        if key=='cylinder':
            ax.set_xlim(-1,100)
            ax.set_xlabel('Frame',labelpad=6)
        ax.set_title(title,loc='left',fontsize=12,pad=10,weight='bold')
        ax.set_ylabel('Local coordinate',labelpad=8)
        for k,(z,c) in enumerate(zip((a,b),colors)):
            used = (l1>l0)==k
            ax.plot(x,np.where(used,z,np.nan),color=c,linewidth=2,
                    marker='o' if i==2 else None,markersize=3.2)
        if key=='lo':
            for u,label in zip([3e3,7e3,9e3],['Training prefix','Validation','Test']):
                ax.text(u,1.08,label,ha='center',transform=ax.get_xaxis_transform(),
                        fontsize=9,color='#51616e')
            axes[1].plot(x,err,color='#394f72',lw=1.5)
            axes[1].set_ylim(-.001,.021)
            axes[1].set_yticks([0,.005,.01,.015,.02])
            axes[1].set_ylabel('Hard error',labelpad=6)
            axes[1].set_title('LO    /    Normalized error per frame',loc='left',fontsize=11,pad=9)
            axes[1].set_xlabel('Frame',labelpad=4)
    fig.legend([Line2D([0],[0],color=c,lw=3) for c in colors],['Expert 0','Expert 1'],
               loc='upper left',frameon=False,ncol=2,bbox_to_anchor=(.069,.996))
    fig.text(.976,.964,'K = 2     /     d = 1     /     Seed 1     /     After denoising updates',
             fontsize=10,ha='right',color='#51616e')
    fig.text(.08,.026,'Each colour uses its own coordinate system. Continuity is evaluated after decoding both experts at the same endpoints.',
             fontsize=9,color='#51616e')
    fig.savefig(HERE/'results/patch_traces.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    main()
