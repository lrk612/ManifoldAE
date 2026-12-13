"""Compare three seeds of each scalar atlas, with no test-time teacher for either fit."""
from statistics import mean

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from report import HERE,rows


def plot():
    root = HERE/'results'
    def read(name):
        return rows(root/(name+'.csv'))
    scores,domains,routes = map(read,['compact_scores','compact_domains','compact_tangent'])
    prev,detail = map(read,['patch_scores','patch_domains'])
    names = ('circle','cylinder','lo')
    methods = ('reference','distilled','direct')
    colors = ('#53627C','#027D83','#C34519')
    labels = ['Local reference','Frozen MoE + compact maps','Compact, trained directly']
    fig,axes = plt.subplots(1,3,figsize=(11.7,4.4))
    fig.subplots_adjust(left=.096,right=.98,bottom=.24,top=.77,wspace=.18)
    for j,name in enumerate(names):
        for i,method in enumerate(methods):
            y = 2-j+.205*(1-i)
            points = []
            for seed in range(1,4):
                tag = 'regularJ/'+name if seed==1 else f'repeatsJ/{name}{seed}'
                def subset(data,ref=None):
                    if ref is not None and method=='reference':
                        return [r for r in ref if r['tag']==tag and r['variant']=='denoise']
                    return [r for r in data if r['name']==name and int(r['seed'])==seed
                            and r['variant']==method]
                test, = (r for r in subset(scores,prev) if r['split']=='test')
                route, = subset(routes)
                peak = max(float(r['rho']) for r in subset(domains,detail))
                points.append([float(test['hard']),peak,float(route['soft_dmax'])])
            for ax,u in zip(axes,np.array(points).T):
                ax.plot([u.min(),u.max()],[y,y],color=colors[i],lw=2)
                ax.scatter(mean(u),y,s=43,marker=('o','s','D')[i],color=colors[i],zorder=4)
    for i,ax in enumerate(axes):
        ax.set_ylim(-.45,2.45)
        ax.set_yticks([2,1,0],['Circle','Cylinder','LO'] if not i else ['']*3)
        ax.set_xscale('log')
        ax.set_xlim(*[(3.e-5,.031),(.004,1.3),(.01,1.3)][i])
        ax.set_axisbelow(True)
        ax.grid(axis='x',lw=.6,color='#C7D0DB')
        ax.set_title(['Hard NRMSE','Worst chart secant ratio','Worst Soft tangent error'][i],
                     fontsize=11,loc='left',pad=12,fontweight='semibold')
        if i:
            ax.axvline(1,ls='--',color='#86554D',lw=1)
        for z in (.5,1.5):
            ax.axhline(z,color='#DCE1E7',lw=.65)
        ax.tick_params(left=False,labelsize=10)
        ax.spines[['top','left','right']].set_visible(False)
        ax.spines['bottom'].set_color('#ABB4BF')
    handles = [Line2D([],[],marker=m,color=c,lw=0,label=s) for m,c,s in zip('osD',colors,labels)]
    fig.legend(handles=handles,loc='upper center',ncol=3,frameon=False,bbox_to_anchor=(.5,.992))
    fig.text(.096,.07,'Markers show three-seed means. Lines span the observed range. '
             'LO uses its test tail for NRMSE and the full track for derivatives and secants.',
             color='#384B5B',fontsize=9)
    fig.savefig(root/'compact.png',dpi=150,facecolor='white',bbox_inches='tight')
    plt.close(fig)


if __name__=='__main__':
    plot()
