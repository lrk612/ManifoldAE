"""Zoom in on two observed trajectories whose meeting point moves across an edge."""
import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


def plot(folder):
    data = [r for r in rows(folder/'edge_trace.csv') if r['case']=='ks']
    ink,muted,line = '#183048','#556a7b','#dae3ea'
    colors = ('#006cb7','#c75a15')
    fig = plt.figure(figsize=(11,6.3))
    def label(x,y,t,size=11,c=ink,bold=False,ha='left'):
        fig.text(x,y,t,color=c,ha=ha,va='center',fontsize=size,weight='bold' if bold else 'normal')
    label(.052,.937,'The crossing moves past frame 11 on arc A',17,bold=True)
    label(.052,.878,'KS A   /   expert 1   /   held-out perturbations      •      identical axes in both panels',11,muted)
    for col,(tag,title) in enumerate([('base','Before the coordinate update'),('span','After the coordinate update')]):
        left = .073+col*.48
        label(left,.805,title,12,bold=True)
        ax = fig.add_axes([left,.349,.395,.421])
        ax.set_aspect('equal',adjustable='box')
        ax.set_xlim(-37.9,-29.1)
        ax.set_ylim(86.2,91.6)
        ax.set_xticks([-37,-35,-33,-31])
        ax.set_yticks([87,89,91])
        ax.tick_params(length=0,labelsize=9,colors=muted,pad=5)
        ax.grid(color='#ecf0f4',lw=.7)
        for spine in ax.spines.values():
            spine.set_color(line)
        for side,color in enumerate(colors):
            sub = [r for r in data if r['tag']==tag and int(r['side'])==side]
            values = np.array([[float(r[f]) for f in ('time','z1','z2')] for r in sub])
            time,x,y = values.T
            x,y = x*1000,y*1000
            u,v = [float(sub[0][q]) for q in ('first','last')]
            ax.plot(x,y,color=color,lw=2.5,solid_capstyle='round')
            at = u if col==0 else v
            def mark(t,**kwargs):
                i = abs(time-t).argmin()
                ax.scatter([x[i]],[y[i]],zorder=5,**kwargs)
            if col:
                mark(u,s=58,facecolor='white',edgecolor=color,linewidth=2.3)
            if side==0:
                mark(at,s=126,marker='o',facecolor='white',edgecolor=ink,linewidth=1.8)
                mark(at,s=20,marker='o',color=ink)
            label(left,.261-side*.051,'Arc '+('A','B')[side],10.5,color,True)
            frame = int(sub[0]['frame'])%21
            label(left+.078,.261-side*.051,f'Crossing at frame {frame+at:.3f}',10.5)
        if not col:
            ax.set_ylabel('Second coordinate',fontsize=9,color=muted)
    label(.073,.134,'Black rings mark intersections. Colored rings show the same two observations that met before the update.',10.2,muted)
    label(.073,.079,'Both coordinates use the original chart whitening and are shown in thousandths. Frame numbers start at zero within each run.',9.4,muted)
    fig.savefig(folder/'edge_shift.png',dpi=155,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
