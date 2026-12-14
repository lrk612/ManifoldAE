"""Show observed versus reconstructed directions at confirmed chart collisions."""
from statistics import mean
import matplotlib.pyplot as plt

from report import HERE,rows


def plot(folder):
    data = rows(folder/'corridor_probe.csv')
    cases = ['ks','l8','l23']
    group = [[r for r in data if r['case']==case and r['tag']=='grow_none'] for case in cases]
    names = ['KS bursts','Lorenz K8','Lorenz K23']
    colors = ['#087970','#b34b24','#215998']
    ink,gray = '#142f46','#486277'
    fig = plt.figure(figsize=(12.4,5.0),facecolor='white')
    fig.text(.04,.875,'Which directions survive at a chart collision?',color=ink,weight='bold',fontsize=19)
    fig.text(.04,.793,'Two inputs share a chart coordinate. A value of 1 means the direction or distance is fully retained.',
             color=gray,fontsize=11.4)
    def panel(x,title,fields,labels):
        ax = fig.add_axes([x,.249,.32,.353])
        fig.text(x,.687,title,color=ink,weight='bold',fontsize=12)
        ax.set(ylim=(-.53,2.55),xlim=(-.025,1.16),xticks=[0,.25,.5,.75,1])
        ax.set_xticklabels(['0','0.25','0.5','0.75','1'])
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.grid(axis='x',color='#d9e2e9',linewidth=.8)
        ax.tick_params(colors=gray,length=0,pad=4,labelsize=9)
        for i,q in enumerate(group):
            y = 2-i
            values = [mean(float(r[f]) for r in q) for f in fields]
            ax.plot([min(values),max(values)],[y,y],color='#bdcbd4',linewidth=2,zorder=1)
            for j,val in enumerate(values):
                ax.scatter([val],[y],color=colors[j],s=51,marker=('o','s','D')[j],zorder=3,
                           label=labels[j] if not i else None)
                ax.text(val,y+.17 if j!=1 else y-.31,f'{val:.3f}',ha='center',
                        va='baseline',fontsize=9,color=colors[j],weight='bold')
            if x<.4:
                count = sum(int(r['confirmed']) for r in q)
                ax.text(-.07,y,names[i],ha='right',va='center',color=ink,fontsize=10.5,weight='bold')
                ax.text(-.07,y-.30,f'{count} pairs',ha='right',va='center',color=gray,fontsize=9)
        ax.legend(frameon=False,loc='lower left',bbox_to_anchor=(-.04,1.012),fontsize=9,
                  handletextpad=.3,ncol=len(fields),columnspacing=1.05,borderaxespad=0,labelcolor=gray)
    panel(.19,'Projection onto the decoder tangent plane',('velocity','chord'),
          ('Trajectory velocity','Chord between inputs'))
    panel(.625,'Output distance / input distance',('p1','soft_gain'),('Phase 1','Soft MoE'))
    fig.text(.04,.094,'Reference model. KS uses Hermite interpolation. Lorenz uses the continuous numerical solution.',
             fontsize=10,color=gray)
    fig.text(.04,.041,'Each mark is a median over pairs, averaged over four held-out initializations for Lorenz. Velocity uses the weaker endpoint.',
             fontsize=10,color=gray)
    fig.savefig(folder/'corridor_planes.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
