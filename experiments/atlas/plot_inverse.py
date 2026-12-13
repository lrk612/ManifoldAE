"""Plot independent comparisons. The pointwise Gauss-Newton step is diagnostic only."""
import matplotlib.pyplot as plt
import numpy as np

from report import HERE,rows


DIR = HERE/'results'
BASE,TEAL,BLUE,AMBER = '#526b84','#01776d','#4775af','#ce7026'


def main():
    scores,gn,lo = [rows(DIR/(key+'.csv')) for key in ('inverse_fit','stationarity','path_fit')]
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.spines.left':False,'axes.edgecolor':'#c2cbd2',
                         'text.color':'#172e43','xtick.color':'#51616e','ytick.color':'#51616e'})
    fig,axes = plt.subplots(2,2,figsize=(11.6,7.3))
    fig.subplots_adjust(left=.072,right=.977,top=.865,bottom=.144,wspace=.22,hspace=.76)
    colors = [BASE,TEAL,AMBER,BLUE]
    labels = ['Original','Derivative','Joint','Joint + noise']
    for ax,key,top,fmt in zip(axes[0],['test_bad','soft_w1'],[11900,1.32],[',.0f','.3f']):
        for j,mode in enumerate(['original','derivative','joint','preserve_joint']):
            y = np.array([float(v[key]) for v in scores if v['split']=='bursts' and v['variant']==mode])
            assert len(y)==5
            ax.bar(j,y.mean(),width=.62,color=colors[j])
            ax.scatter(j+np.linspace(-.17,.17,len(y)),y,s=20,c='#182e43',edgecolor='white',lw=.6,zorder=3)
            ax.text(j,y.max()+.035*top,format(y.mean(),fmt),ha='center',size=9)
        ax.set_xticks(range(4),labels)
        ax.set_ylim(0,top)
    left,right = axes[1]
    for j,mode in enumerate(['direct','corrected']):
        values = []
        for k in [8,22,23,30]:
            row, = [v for v in gn if v['variant']=='original' and int(v['K'])==k]
            values.append(sum(int(row[mode+'_'+s+'_bad']) for s in ('test','cross')))
        bars = left.bar(np.arange(4)+(j-.5)*.35,values,width=.32,color=[BASE,TEAL][j],
                        label=['Original','One Gauss–Newton step'][j])
        left.bar_label(bars,padding=3,fontsize=9)
    left.set_xticks(range(4),['K = 8','K = 22','K = 23','K = 30'])
    left.set_ylim(0,335)
    left.legend(loc='upper left',frameon=False,fontsize=9)
    for j,mode in enumerate(['control','expand']):
        values = [float(v['hard_nrmse']) for v in lo if v['model']==mode and v['split']=='test']
        bars = right.bar(np.arange(3)+(j-.5)*.35,values,width=.32,color=[BASE,TEAL][j],
                         label=['Control','Endpoint augmentation'][j])
        right.bar_label(bars,fmt='%.3f',padding=3,fontsize=9)
    right.set_xticks(range(3),['Seed 1','Seed 2','Seed 3'])
    right.set_ylim(0,.224)
    right.legend(loc='upper left',frameon=False,ncol=2,fontsize=9)
    titles = ['Failing pairs within the held-out bursts','Soft generation distance',
              'Failing held-out and cross pairs','Hard test reconstruction NRMSE']
    for ax,title in zip(axes.flat,titles):
        ax.set_title(title,loc='left',fontsize=11,pad=9,color='#314557')
        ax.tick_params(length=0,pad=5)
        ax.set_axisbelow(True)
        ax.grid(axis='y',color='#e2e8ed',lw=.8)
    fig.text(.072,.955,'KS    /    Last-layer calibration',weight='bold',fontsize=12)
    fig.text(.977,.955,'Bars show means. Dots show the five fine-tuning seeds.',
             color='#51616e',ha='right',fontsize=9.5)
    fig.text(.072,.49,'Lorenz    /    Coordinate diagnostic',weight='bold',fontsize=12)
    fig.text(right.get_position().x0,.49,'LO    /    Paired training runs',weight='bold',fontsize=12)
    fig.text(.072,.051,'A failing pair violates the residual secant bound. Counts include every candidate chart.',
             color='#51616e',fontsize=9)
    fig.text(.072,.025,'The Lorenz diagnostic uses one held-out batch (20,000 frames). Neither LO model passes any of its 35 test switches.',
             color='#51616e',fontsize=9)
    fig.savefig(DIR/'inverse_fit.png',dpi=155)
    plt.close(fig)


if __name__=='__main__':
    main()
