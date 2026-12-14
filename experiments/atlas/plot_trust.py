"""One verified crossing and the sensitivity of the four endpoint tests."""
import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


def plot(folder):
    data = rows(folder/'trust_density.csv')
    trace = [r for r in rows(folder/'trust_trace.csv')
             if r['case']=='l8' and r['split']=='20270725']
    ink,muted,line = '#142c42','#4b6578','#d4e0e7'
    colors = ('#006fa4','#be4d23')
    fig = plt.figure(figsize=(11,5.65))
    def label(x,y,t,size=11,c=ink,bold=False):
        fig.text(x,y,t,fontsize=size,color=c,weight='bold' if bold else 'normal',
                 va='center',ha='left')
    label(.047,.925,'A chart crossing can hide between sampled frames',17,bold=True)
    label(.047,.851,'Lorenz    /    two-dimensional coordinates    /    fixed encoder after constrained fitting',11,muted)
    label(.047,.744,'Two arcs in the same chart',12,bold=True)
    label(.534,.744,'Crossings flagged by endpoint secants',12,bold=True)
    ax = fig.add_axes([.06,.245,.391,.428])
    ax.set_aspect('equal',adjustable='box')
    for s,color in enumerate(colors):
        part = [r for r in trace if int(r['side'])==s]
        z = np.array([[float(r[f]) for r in part] for f in ('z1','z2')])
        t = np.array([float(r['tick']) for r in part])
        root = float(part[0]['root'])
        if s==0:
            center = np.array([[np.interp(root,t,v)] for v in z])
        angle = np.deg2rad(40.)
        c,b = np.cos(angle),np.sin(angle)
        x,y = 1000*np.array([[c,b],[-b,c]])@(z-center)
        ax.plot(x,y,lw=2.4,color=color,label='Trajectory '+part[0]['track'])
        ax.scatter(x[[0,-1]],y[[0,-1]],s=47,color=color,zorder=4)
    ax.scatter(0,0,color='white',s=71,edgecolor=ink,linewidth=1.8,zorder=5)
    ax.margins(.12)
    ax.legend(loc='upper left',fontsize=9,frameon=False,labelcolor=ink)
    ax.locator_params(axis='both',nbins=4)
    ax.set_xlabel('Local coordinate 1',color=muted,fontsize=10)
    ax.set_ylabel('Local coordinate 2',color=muted,fontsize=10)
    ax2 = fig.add_axes([.556,.245,.39,.428])
    steps = [1,2,4,8,16,32,64]
    for j,case in enumerate(('l8','l23')):
        group = [r for r in data if r['case']==case]
        def total(d,f):
            return sum(int(r[f]) for r in group if int(r['parts'])==d)
        n = total(1,'roots')
        val = [100*total(d,'violated')/n for d in steps]
        ax2.plot(range(7),val,marker=('o','s')[j],ms=6,color=colors[j],
                 linewidth=2,label=f'K{case[1:]}   ({n} crossings)')
    ax2.set_xlim(-.2,6.2)
    ax2.set_xticks(range(7),steps)
    ax2.set_ylim(-3,103)
    ax2.set_yticks(range(0,101,25),[f'{n}%' for n in range(0,101,25)])
    ax2.set_xlabel('Subintervals per time step',color=muted,fontsize=10)
    ax2.legend(loc='upper left',fontsize=9,frameon=False,labelcolor=ink)
    for a in (ax,ax2):
        a.set_axisbelow(True)
        a.grid(color='#e7eff2',lw=.8)
        a.tick_params(axis='both',colors=muted,labelsize=9,length=0,pad=5)
        for edge in a.spines.values():
            edge.set_color(line)
    k = trace[0]['expert']
    label(.047,.104,f'K8, chart {k}. All four endpoint pairs pass.',10,ink,True)
    label(.047,.051,'Centered at the crossing, rotated 40° clockwise, scaled by 1,000.',9.5,muted)
    label(.534,.104,'The same roots are checked at every resolution.',10,ink,True)
    label(.534,.051,'Dense ODE output is used only for evaluation.',9.5,muted)
    fig.savefig(folder/'trust_density.png',dpi=180)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
