"""Show grid sensitivity, derivative checks and the scope of the fitted constraint."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_surface import INK,SLATE,ORANGE,TEAL
from report import HERE,rows


def plot(dest):
    grid = rows(dest/'implicit_grid.csv')
    guard = rows(dest/'implicit_guard.csv')
    scope = rows(dest/'implicit_scope.csv')
    fig,(a,b,c) = plt.subplots(1,3,figsize=(12.5,4.55))
    fig.subplots_adjust(left=.065,right=.972,top=.687,bottom=.24,wspace=.51)
    fig.text(.035,.89,'Chart transitions under a learned implicit constraint',
             fontsize=17,color=INK,weight='semibold')
    fig.text(.035,.797,'Four surfaces  /  Three training seeds  /  Fixed chart domains and intrinsic dimensions',
             color=SLATE,fontsize=10.5)
    for ax,label in zip((a,b,c),('Out-of-domain transitions','Worst derivative error','Accepted training clouds')):
        ax.set_title(label,loc='left',pad=13,color=INK,fontsize=11,weight='semibold')
        ax.spines[:].set_visible(False)
        ax.tick_params(colors=SLATE,length=0,pad=7,labelsize=9.6)
    for steps,color,dx in [(3,ORANGE,-.17),(7,SLATE,.17)]:
        for i,n in enumerate((96,192,384)):
            count = sum(int(q['outside']) for q in grid if int(q['grid'])==n and int(q['steps'])==steps)
            a.bar(i+dx,count,.31,color=color)
            a.text(i+dx,count+.7,str(count),ha='center',color=color,fontsize=10)
    a.set(ylim=(-.2,27),xticks=[0,1,2],xticklabels=['96²','192²','384²'],yticks=[])
    a.axhline(0,color='#ccd7df',lw=.8)
    a.text(.07,-.282,'3 steps',color=ORANGE,transform=a.transAxes,fontsize=10)
    a.text(.46,-.282,'7 steps',color=SLATE,transform=a.transAxes,fontsize=10)
    a.text(.51,-.44,'No extra damping',color=SLATE,transform=a.transAxes,ha='center',fontsize=9)
    b.set_yscale('log')
    b.axhline(1.,ls='--',lw=1,color=SLATE)
    b.set(ylim=(.045,88),xticks=[0,1],xticklabels=['Scale 1','Scale 0.5'],
          yticks=[.1,1,10],yticklabels=['0.1','1','10'],xlim=(-.6,1.6))
    b.minorticks_off()
    for i,scale in enumerate((1.,.5)):
        sub = [r for r in guard if float(r['scale'])==scale]
        for col,color,dx in [('domain',TEAL,-.16),('soft',ORANGE,.16)]:
            v = max(float(q['mesh_'+col+'_max']) for q in sub)
            b.scatter(i+dx,v,s=54,color=color)
            b.annotate(f'{v:.3g}',(i+dx,v),xytext=(0,9),textcoords='offset points',ha='center',color=color)
    b.text(.06,-.282,'In-domain expert',color=TEAL,transform=b.transAxes,fontsize=10)
    b.text(.76,-.282,'Soft',color=ORANGE,transform=b.transAxes,fontsize=10)
    b.text(.5,-.44,'Damped, 7 steps, 128² mesh',color=SLATE,transform=b.transAxes,ha='center',fontsize=9)
    for i,level in enumerate((0.,.0001,.01)):
        sel = [q for q in scope if float(q['noise'])==level]
        n = sum(int(q['selected']) for q in sel)
        for j in range(len(sel)):
            c.add_patch(Rectangle((j*.92,i-.135),.77,.27,color=TEAL if j<n else '#dae3e8',lw=0))
        c.text(.92*len(sel)+.38,i,f'{n} / {len(sel)}',va='center',fontsize=10,color=INK)
    c.set(xlim=(-.4,24),ylim=(2.4,-.45),xticks=[],yticks=[0,1,2],
          yticklabels=['Original','+ 0.01%','+ 1%'])
    c.text(.5,-.282,'Added RMS noise',ha='center',color=SLATE,transform=c.transAxes,fontsize=10)
    c.text(.5,-.44,'Noise tested on the five clean fits',color=SLATE,transform=c.transAxes,ha='center',fontsize=9)
    fig.savefig(dest/'implicit_scope.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
