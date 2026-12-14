"""Separate the candidate ceiling from recall under a fixed screening budget."""
import matplotlib.pyplot as plt

from report import HERE,rows


def plot(folder):
    data = rows(folder/'separator_budget.csv')
    cases = ('ks','l8','l23')
    names = ('KS bursts','Lorenz K8','Lorenz K23')
    labels = [('distance','Observation gap','#81929e'),('strength','Signed response','#ac551e'),
              ('lower','Farthest-pair bound','#5066a0'),('matched','Matched distance ratio','#00796e')]
    ink,gray,pale = '#142f46','#50687a','#e4ebef'
    fig = plt.figure(figsize=(12.6,5.65),facecolor='white')
    fig.text(.047,.875,'Can early geometry flag new chart collisions?',color=ink,fontsize=19,weight='bold')
    fig.text(.047,.794,'Each score can flag 1% of the same candidate pool. Bars show the fraction of all new edge pairs found.',
             fontsize=11.4,color=gray)
    left = .258
    for i,(case,name) in enumerate(zip(cases,names)):
        batch = [r for r in data if r['case']==case and r['denom']=='100' and
                 r['exclusion']=='all' and r['split'] not in ('val_bursts','20270919','20270926')]
        def count(metric,key):
            return sum(int(r[key]) for r in batch if r['metric']==metric)
        n,covered,budget = [count('distance',key) for key in ('new','covered','budget')]
        x = left+.239*i
        ax = fig.add_axes([x,.265,.193,.375])
        ax.set(xlim=(0,1.01),ylim=(-.56,3.56),xticks=[0,.5,1],xticklabels=['0','50%','100%'])
        ax.set_axisbelow(True)
        ax.grid(axis='x',color=pale,linewidth=.8)
        ax.spines[:].set_visible(False)
        ax.set_yticks([])
        ax.tick_params(axis='x',length=0,labelsize=9,colors=gray,pad=7)
        fig.text(x,.7,name,color=ink,weight='bold',fontsize=12.8)
        fig.text(x,.653,f'{n:,} new pairs   /   {budget:,} flagged',color=gray,fontsize=9.6)
        ax.axvline(covered/n,color=gray,linestyle=(0,(2,3)),linewidth=1.2)
        for j,(key,label,color) in enumerate(labels):
            y = 3-j
            hit = count(key,'hits')
            ax.barh(y,hit/n,color=color,height=.38)
            ax.text(hit/n+.027,y,str(hit),va='center',ha='left',color=color,weight='bold',fontsize=11)
            if i==0:
                ax.text(-.075,y,label,ha='right',va='center',fontsize=10.7,color=ink,clip_on=False)
    fig.text(.047,.121,'Numbers give hits. Dashed lines show the maximum recall possible within each candidate pool.',
             color=gray,fontsize=10.6)
    fig.text(.047,.064,'Held-out tracks, frozen gate. Prior roots on the same expert and edge pair are excluded.',
             color=gray,fontsize=10.6)
    fig.savefig(folder/'separator_risk.png',dpi=160)
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
