"""Contrast the fixed-weights gate test on surfaces and on held-out trajectories."""
import matplotlib.pyplot as plt
import numpy as np

from domain_report import SURFACES
from plot_surface import INK,SLATE,TEAL,ORANGE
from report import HERE,rows


def plot(dest):
    controls = rows(dest/'mix_control.csv')
    transfer = rows(dest/'mix_transfer.csv')
    fig,(a,b) = plt.subplots(1,2,figsize=(12.2,5))
    fig.subplots_adjust(left=.081,right=.955,bottom=.25,top=.698,wspace=.47)
    fig.text(.036,.89,'Restricting Soft weights to chart interiors',fontsize=17,weight='semibold',color=INK)
    fig.text(.036,.806,'Same scores and experts within each pair',color=SLATE,fontsize=10.3)
    fig.text(.654,.806,'●  Softmax',color=SLATE,fontsize=10.4)
    fig.text(.788,.806,'●  Compact support',color=TEAL,fontsize=10.4)
    for ax,title in [(a,'Surfaces   /   Worst tangent error'),(b,'Dynamics   /   Points with error ≥ 1')]:
        ax.set_title(title,loc='left',fontsize=11.4,color=INK,pad=13,weight='semibold')
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.tick_params(colors=SLATE,length=0,labelsize=9.7,pad=6)
    a.set_yscale('log')
    a.set_ylim(1.e-10,2.e2)
    a.set_yticks([1.e-9,1.e-6,1.e-3,1.,100],['1e−9','1e−6','1e−3','1','100'])
    a.axhline(1.,lw=1,ls='--',color=ORANGE)
    a.set_xlim(-.46,3.46)
    a.set_xticks(range(4),['Sphere','Torus','Möbius','Klein'])
    for i,name in enumerate(SURFACES):
        pair = [max(float(r['mesh_soft_max']) for r in controls if r['name']==name and r['mode']==mode)
                for mode in ('raw','frozen')]
        x = [i-.11,i+.11]
        a.plot(x,pair,lw=1.6,color='#b2c7cd',zorder=1)
        a.scatter(x,pair,s=54,c=[SLATE,TEAL],zorder=2)
    grouped = [r for r in transfer if r['basis']=='trajectory']
    old,new = [np.array([int(r['soft_bad']) for r in grouped if r['mode']==mode])
               for mode in ('raw','frozen')]
    y = np.arange(len(old))
    b.set_yticks(y,['Lorenz  K8','K22','K23','K30','KS  original','KS  derivative'])
    b.set_ylim(len(old)-.5,-.5)
    b.set_xlim(-15,max(new)*1.13)
    b.set_xticks([0,50,100,150,200])
    b.axhline(3.5,color='#dee7eb',lw=1)
    b.hlines(y,old,new,color='#b2c7cd',lw=1.6)
    for v,color,dx,align in [(old,SLATE,-8,'right'),(new,TEAL,8,'left')]:
        b.scatter(v,y,s=43,color=color,zorder=2)
        for x,i in zip(v,y):
            b.annotate(str(x),(x,i),xytext=(dx,0),textcoords='offset points',ha=align,va='center',
                       fontsize=9.3,color=color)
    fig.text(.04,.091,'128² samples per surface, maximum over three seeds.',fontsize=9.8,color=SLATE)
    fig.text(.535,.091,'20,000 points per Lorenz model, 8,988 per KS model.',fontsize=9.8,color=SLATE)
    fig.text(.04,.039,'The surface models use the damped implicit correction. The dynamics models retain their original decoders.',
             fontsize=9.5,color=SLATE)
    fig.savefig(dest/'mix_support.png',dpi=165,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
