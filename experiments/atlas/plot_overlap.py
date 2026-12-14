"""Compare the two widths and tangent supervision at the same 10,650 ordered pairs."""
from statistics import mean
from matplotlib import pyplot as plt

from plot_surface import INK,SLATE,TEAL,ORANGE
from report import HERE,rows


def plot(root):
    a = rows(root/'overlap_ablation.csv')
    fig,axes = plt.subplots(1,3,figsize=(11.9,4.5),sharey=True)
    fig.subplots_adjust(left=.192,right=.97,bottom=.195,top=.68,wspace=.23)
    fig.text(.038,.88,'Does fitting tangents improve chart transitions?',color=INK,
             fontsize=17,weight='semibold')
    fig.text(.038,.79,'Four surfaces   /   Three training seeds   /   Fixed gates and local coordinates',
             color=SLATE,fontsize=10.5)
    modes = ['same_core','same_jet','wide_core','wide_jet']
    colors = [SLATE,TEAL,SLATE,TEAL]
    titles = ['Out of domain','Worst triple derivative error','Mean Soft NRMSE']
    for ax,title,key,reduce in zip(axes,titles,['lost','triple_c1_max','soft'],[sum,max,mean]):
        ax.set_title(title,loc='left',color=INK,pad=12,fontsize=11,weight='semibold')
        vals = [reduce(float(r[key]) for r in a if r['mode']==m) for m in modes]
        ax.set_xlim(0,max(vals)*1.43)
        ax.set_ylim(3.6,-.6)
        ax.set_xticks([])
        ax.spines[:].set_visible(False)
        ax.set_yticks(range(4),['384   position','384   + tangent','768   position','768   + tangent'])
        ax.tick_params(length=0,labelsize=10.5,colors=SLATE,pad=10)
        ax.axhline(1.5,color='#E0E8E9',lw=.9)
        ax.barh(range(4),vals,height=.53,color=colors)
        for i,v in enumerate(vals):
            label = f'{v:.0f}' if key=='lost' else f'{v:.3f}' if key=='triple_c1_max' else f'{v:.6f}'
            ax.annotate(label,(v,i),(6,0),textcoords='offset points',va='center',color=INK,fontsize=10)
    fig.text(.038,.06,'Widths count Fourier frequencies in the shared decoder. All rows use 10,650 ordered pairs and 804 ordered triples.',
             color=SLATE,fontsize=9.8)
    fig.savefig(root/'overlap_fit.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
