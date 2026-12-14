"""Plot only paired controls with frozen chart coordinates and gate."""
from matplotlib import pyplot as plt
import numpy as np

from plot_surface import INK,SLATE,TEAL,ORANGE
from report import HERE,rows


def plot(folder):
    scores = rows(folder/'domain_scores.csv')
    mesh = rows(folder/'domain_mesh.csv')
    fig,axes = plt.subplots(2,2,figsize=(11.6,6.8))
    fig.subplots_adjust(left=.086,right=.965,top=.79,bottom=.115,wspace=.23,hspace=.55)
    fig.text(.04,.93,'Same coordinates, different inverse',color=INK,fontsize=18,weight='bold')
    fig.text(.04,.87,'Only the shared readout changes. Both surfaces use eight two-dimensional charts.',
             fontsize=11,color=SLATE)
    modes = ['flat','taper','core','secant']
    x = np.arange(4)
    for ax,(title,field,items) in zip(axes.flat,[
        ('Hard reconstruction  /  NRMSE','hard',scores),
        ('Worst gap between decoded points','gap_max',mesh),
        ('Failed two-sided switch checks','both_ok',mesh),
        ('Candidate residual derivatives ≥ 1','domain_bad',mesh)]):
        ax.set_title(title,loc='left',fontsize=12,color=INK,weight='semibold',pad=9)
        for i,(name,color) in enumerate([('torus',TEAL),('klein',ORANGE)]):
            rec = [r for r in items if r['tag']==f'orthP/{name}1a4' and r.get('split','test')=='test']
            assert [r['mode'] for r in rec]==modes
            fail = field=='both_ok'
            vals = [round((1-float(r[field]))*int(r['edges'])) if fail else float(r[field]) for r in rec]
            bars = ax.bar(x+(i-.5)*.425,vals,.36,color=color,label=name.title(),zorder=2)
            for bar,v in zip(bars,vals):
                digits = (f'{v:.4f}' if field=='hard' else f'{v:.3f}')
                ax.annotate(str(int(v)) if field in ('both_ok','domain_bad') else digits.lstrip('0'),
                            xy=(bar.get_x()+bar.get_width()/2,v),xytext=(0,4),textcoords='offset points',
                            ha='center',va='bottom',color=color,fontsize=8.5)
        ax.set_xticks(x,['Uniform','Taper','Core','Core + secants'])
        ax.tick_params(length=0,labelsize=9,colors=SLATE,pad=6)
        ax.spines[:].set_visible(False)
        ax.grid(axis='y',color='#e4ebee',zorder=0)
        ax.margins(y=.23,x=.03)
        ax.set_ylim(bottom=0)
    axes[0,0].legend(loc='upper right',frameon=False,ncol=2,labelcolor=INK)
    fig.text(.04,.025,'The apparent zero switch failures use a 5% tolerance. The differential check still finds local errors.',
             color=SLATE,fontsize=10)
    fig.savefig(folder/'domain_inverse.png',dpi=180,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
