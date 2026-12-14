"""Paired generation effects and derivative errors on identical supports."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

from report import HERE,NAMES,rows


CASES = ('ks','l8','l23')
LABELS = ('KS  ·  K4','Lorenz  ·  K8','Lorenz  ·  K23')
BLUE,RED,TEAL,DARK = '#365a9e','#ca5e34','#008073','#1c3248'


def plot(folder):
    paths = rows(folder/'ramp_path.csv')
    samples = rows(folder/'ramp_samples.csv')
    result = rows(folder/'ramp_surface.csv')+rows(folder/'ramp_readout.csv')
    def vals(records,c,mode,k):
        return np.array([float(r[k]) for r in records if r['case']==c and r['tag']==mode
                         and (c!='ks' or r.get('split','bursts')=='bursts')])
    plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'font.size':10,
                         'axes.edgecolor':'#b6c7d6','text.color':DARK,'axes.labelcolor':DARK,
                         'xtick.color':DARK,'ytick.color':DARK,'axes.titleweight':'bold'})
    fig = plt.figure(figsize=(12.3,9.5))
    layout = fig.add_gridspec(3,3,left=.097,right=.975,top=.907,bottom=.067,
                              height_ratios=[1,1.25,1.24],wspace=.22,hspace=.75)
    def section(y,text):
        fig.text(.022,y,text,size=13,weight='bold')
    def legend(y,pairs):
        h = [Line2D([],[],color=color,lw=2.6,label=name) for color,name in pairs]
        fig.legend(handles=h,loc='center right',bbox_to_anchor=(.984,y),
                   frameon=False,ncol=len(h),handlelength=1.4)
    section(.96,'A    Fraction of the learned parameter change')
    legend(.966,[(BLUE,'Gate'),(RED,'Chart decoder')])
    section(.655,'B    Change in generation distance from the original model')
    legend(.661,[(TEAL,'Soft'),(RED,'Hard')])
    for j,c in enumerate(CASES):
        ax = fig.add_subplot(layout[0,j])
        ax.set_title(LABELS[j],fontsize=11,pad=7)
        z = lambda f:vals(paths,c,'protected',f)
        for f,color,style in [('gate',BLUE,'o-'),('inverse',RED,'s--')]:
            ax.plot(z('t'),z(f),style,color=color,lw=1.7,ms=2.5)
        ax.set(ylim=(-.08,1.08),yticks=[0,.25,.5,.75,1],xlabel='Diffusion time')
        ax.grid(axis='y',alpha=.17)
        ax = fig.add_subplot(layout[1,j])
        modes = ['gate','inverse','full','last','worst','protected','band_path']
        for p,(f,color) in enumerate([('soft_w1',TEAL),('hard_w1',RED)]):
            start = vals(samples,c,'start',f)
            y = np.array([(vals(samples,c,m,f)-start)*1000 for m in modes])
            x = np.arange(len(y))+(2*p-1)*.16
            ax.scatter(x[:,None]+np.linspace(-.071,.071,8),y,s=12,color=color,alpha=.52,
                       edgecolors='none')
            ax.scatter(x,y.mean(1),color=color,marker='_',s=135,lw=2.6)
        ax.axhline(0,color=DARK,lw=.9,zorder=0)
        ax.set_xticks(range(len(modes)),['Gate','Decoder','Full','Last','Minimax','Combined','Overlap'],
                      rotation=31,ha='right')
        ax.set(ylim=(-3.3,17.5),yticks=[0,5,10,15])
        ax.grid(axis='y',alpha=.17)
        if not j:
            ax.set_ylabel('Paired '+r'$\Delta W_1\; (10^{-3})$')
    section(.295,'C    Round-trip derivative error on fixed overlaps')
    legend(.301,[(DARK,'Repair'),(TEAL,'Cycle'),(BLUE,'Tie scores'),(RED,'Overlap scores')])
    ax = fig.add_subplot(layout[2,:])
    for offset,m,col in zip([-.27,-.09,.09,.27],['repair','cycle','tie','band'],[DARK,TEAL,BLUE,RED]):
        y = [vals(result,c,m,'roundtrip_p95').mean() for c in (*NAMES,*CASES)]
        ax.bar(np.arange(8)+offset,y,width=.16,color=col,zorder=3)
    ax.set_xticks(np.arange(8),['Circle','Sphere','Torus','Möbius','Klein','KS bursts','Lorenz K8','Lorenz K23'])
    ax.set_ylabel('Mean of P95')
    ax.set_xlim(-.55,7.55)
    ax.grid(axis='y',alpha=.25)
    ax.axvline(4.5,color='#b6c7d6',lw=1,ls='--')
    fig.savefig(folder/'ramp_transfer.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--folder',type=Path,default=HERE/'results')
    plot(p.parse_args().folder)
