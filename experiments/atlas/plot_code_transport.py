"""Side-by-side paired changes on the same trajectories for every method."""
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from report import HERE,rows


GROUPS = [('junction',('base','second','score','mild','both')),
          ('code_transport',('fit','carry','guard','retain')),
          ('joined',('half','sum','limited'))]
CASES = [('ks','KS   /   1'),('ksd','KS   /   2'),('l8','Lorenz   /   K8'),('l23','Lorenz   /   K23')]


def measures(folder):
    result = {case:{} for case,_ in CASES}
    for prefix,tags in GROUPS:
        def read(key):
            return rows(folder/f'{prefix}_{key}.csv')
        ties = [r for r in read('claims') if r['part']=='tie']
        charts,scores,draws = map(read,('charts','scores','draws'))
        for case,_ in CASES:
            parts = ('bursts',) if case.startswith('ks') else ('20270502','20270509')
            for tag in tags:
                def keep(data):
                    return [r for r in data if r['case']==case and r['tag']==tag
                            and ('split' not in r or r['split'] in parts)]
                a,b,c,d = map(keep,(ties,charts,scores,draws))
                if len(a)!=len(parts) or len(c)!=len(parts) or len(d)!=4 or not b:
                    raise ValueError('Incomplete paired evaluation.')
                result[case][tag] = (sum(int(r['all_fail']) for r in a),
                                     sum(int(r['bad']) for r in b),
                                     mean(float(r['soft']) for r in c),
                                     mean(float(r['soft_w1']) for r in d))
    return result


def plot(folder):
    data = measures(folder)
    fig,ax = plt.subplots(figsize=(15,6.5))
    fig.subplots_adjust(left=.018,right=.992,bottom=.02,top=.98)
    ax.set(xlim=(-1.75,17.45),ylim=(14.5,-3.05))
    ax.axis('off')
    ink,muted = '#172f42','#4f6577'
    for n,(case,title) in enumerate(CASES):
        x = 4.4*n
        group = data[case]
        ax.text(x+2,-2.34,title,color=ink,ha='center',size=14,weight='bold')
        for i,label in enumerate(('Failed*','Pairs','Soft','W1')):
            ax.text(x+i+.5,-1.15,label,color=muted,ha='center',size=10,weight='bold')
        for j,(name,values) in enumerate(group.items()):
            y = j+.34*(j>=5)+.34*(j>=9)
            if not n:
                ax.text(-.12,y,name,ha='right',va='center',size=10.5,color=ink,
                        weight='bold' if not j else 'normal')
            for i,(v,b) in enumerate(zip(values,group['base'])):
                good,bad = v<b,v>b
                if i>1:
                    good,bad = round(v,6)<round(b,6),round(v,6)>round(b,6)
                color = '#e1e9f0' if not j else '#cfefe7' if good else '#fbe3d7' if bad else '#f2f5f7'
                ax.add_patch(Rectangle((x+i+.014,y-.462),.972,.924,fc=color,ec='none'))
                ax.text(x+i+.5,y,f'{v:,}' if i<2 else f'{v:.6f}',ha='center',va='center',
                        color=ink,weight='bold' if not j else 'normal',size=8.9)
    ax.text(-1.64,13.27,'* Failed directed handoffs at visible ties. Pairs count secant violations. '
            'Soft is reconstruction error. W1 uses four matched generation seeds.',size=10,color=ink)
    ax.text(-1.64,14.06,'KS uses burst trajectories. Lorenz uses 20270502 and 20270509. '
            'At displayed precision, teal is lower than base and orange is higher.',size=10,color=muted)
    fig.savefig(folder/'code_transport.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
