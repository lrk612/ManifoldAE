"""Display two held-out Lorenz segments and their independently integrated crossing."""
import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


def plot(folder):
    data = rows(folder/'flow_segments.csv')
    record, = [r for r in rows(folder/'flow_witness.csv') if r['case']=='l8' and
               r['split']=='20270502' and r['tag']=='base' and r['solver']=='restart']
    assert record['both_top']==record['valid']=='1'
    ink,muted = '#162e45','#50677b'
    colors = ('#007d80','#cc5531')
    fig,(ax,bx) = plt.subplots(1,2,figsize=(11.6,5.95))
    fig.subplots_adjust(left=.075,right=.97,top=.78,bottom=.205,wspace=.27)
    fig.text(.04,.935,'LORENZ    /    K = 8     ·     EXPERT 7     ·     HELD-OUT SEED 20270502',
             color=muted,weight='bold',fontsize=10)
    for panel,title in [(ax,'Two distinct observations'),(bx,'One intrinsic coordinate')]:
        panel.set_title(title,pad=15,fontsize=14,color=ink,weight='bold')
        panel.tick_params(length=0,pad=7,labelsize=8.7,colors=muted)
        panel.spines[:].set_visible(False)
        panel.grid(color='#dce5ee',lw=.65)
        panel.set_facecolor('#f7fafc')
        panel.set_axisbelow(True)
    for i,key in enumerate(('first','second')):
        values = [r for r in data if r['index']==record[key]]
        points = sorted(values,key=lambda r:float(r['s']))
        root, = [r for r in points if int(r['root'])]
        for panel,u,v,mag in [(ax,'x','y',1.),(bx,'a','b',48.)]:
            x = np.array([float(r[u]) for r in points])
            y = np.array([float(r[v]) for r in points])*mag
            panel.plot(x,y,lw=2.7,color=colors[i],solid_capstyle='round')
            panel.scatter(x[[0,-1]],y[[0,-1]],s=48,facecolor='white',edgecolor=colors[i],
                          zorder=3,linewidth=1.7)
            if panel is ax:
                yy = float(root[v])
                ax.scatter(0.,yy,s=66,zorder=5,color=colors[i],edgecolor='white',linewidth=1.)
                a,b = divmod(int(record[key]),2000)
                ax.text(-.025,(-1)**i*.0227,f'Track {a}   /   frames {b}–{b+1}',
                        color=colors[i],fontsize=10,weight='bold',va='center')
    h = float(record['distance'])/2.
    ax.annotate('',xy=(0.,h),xytext=(0.,-h),arrowprops=dict(arrowstyle='<->',color=ink,lw=1.3,
                shrinkA=5,shrinkB=5))
    ax.text(-.002,.0003,f'Distance   {2*h:.5f}',ha='right',va='center',color=ink,fontsize=10)
    ax.set(xlim=(-.028,.016),ylim=(-.026,.026))
    bx.set(xlim=(-.055,.025),ylim=(-.055,.009))
    bx.scatter(0.,0.,s=76,zorder=6,color=ink,edgecolor='white',linewidth=1.2)
    bx.annotate('Same code',xy=(0,0),xytext=(.009,-.022),fontsize=10,color=ink,ha='center',
                arrowprops=dict(arrowstyle='->',color=ink,shrinkB=6,lw=1.2))
    ax.set_xlabel('Observation plane   /   normalized units',color=muted,labelpad=8)
    bx.set_xlabel('Rotated code   /   vertical coordinate × 48',color=muted,labelpad=8)
    fig.text(.04,.064,'Open circles mark sampled frames. Filled points are inside the sampling intervals. '
             'Both trajectories choose expert 7.',color=ink,fontsize=10)
    fig.text(.04,.021,'The observation plane preserves the full distance between the two marked states. '
             'The code axes are centered at their intersection.',color=muted,fontsize=9.5)
    fig.savefig(folder/'flow_witness.png',dpi=175,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
