"""Fixed-domain comparisons on KS perturbations and new Lorenz trajectories."""
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

from plot_surface import INK,SLATE,TEAL,ORANGE
from report import HERE,rows


TAGS = ('base','chord','dense','edges','slopes')
CASES = [('ks','bursts','KS','Original'),('ksd','bursts','KS','Derivative')]
CASES += [(f'l{k}',seed,f'Lorenz K{k}',seed) for k in (8,23) for seed in ('20261218','20261225')]


def paired(dest):
    data = rows(dest/'regression_scores.csv')
    records = {}
    for case,split,_,_ in CASES:
        block = [r for r in data if r['case']==case and r['split']==split and r['tag'] in TAGS]
        by_tag = {r['tag']:r for r in block}
        if len(block)!=len(TAGS) or set(by_tag)!=set(TAGS):
            raise ValueError('Incomplete or duplicate transfer cases.')
        counts = {(r['n'],r['switches'],r['test_pairs']) for r in block}
        if len(counts)!=1 or any(r['switches']!=r['retained'] or int(r['added'])
                                or int(r['fail'])!=int(r['switches'])-int(r['both']) for r in block):
            raise ValueError('Unpaired supports or switch counts.')
        records[case,split] = [by_tag[t] for t in TAGS]
    return records


def plot(dest):
    data = paired(dest)
    fig = plt.figure(figsize=(15.65,5.55))
    ax = fig.add_axes((.019,.03,.962,.942))
    ax.set(xlim=(0,20.7),ylim=(0,10.35))
    ax.set_axis_off()

    def label(x,y,s,size=11,color=INK,bold=False,align='center'):
        ax.text(x,y,s,fontsize=size,color=color,ha=align,va='center',
                weight='semibold' if bold else 'normal')

    label(.04,9.79,'Reconstruction and chart consistency on held-out trajectories',18,INK,True,'left')
    label(.05,8.97,'KS perturbations and two initial-condition seeds per Lorenz model',11.5,SLATE,False,'left')
    for x,color,key in [(13.12,TEAL,'Lower'),(15.24,SLATE,'Equal'),(17.28,ORANGE,'Higher')]:
        label(x,8.97,'●',11,color)
        label(x+.22,8.97,key,10.5,color,False,'left')
    label(20.59,8.97,'vs. base',10.5,SLATE,False,'right')
    label(.04,7.81,'Evaluation',12,INK,True,'left')
    label(.04,7.07,'Model',10.3,SLATE,False,'left')
    label(2.33,7.07,'Fit / seed',10.3,SLATE)
    panels = [(3.25,1.,'Hard NRMSE  (×10⁻³)','hard',None),
              (8.53,.92,'Failed switches','fail','switches'),
              (14.34,1.05,'Within-chart secant violations','test_bad','test_pairs')]
    for left,width,title,key,total in panels:
        label(left+.06,7.81,title,12,INK,True,'left')
        for j,tag in enumerate(TAGS):
            label(left+width*(j+.5),7.07,tag.capitalize(),10.3,SLATE)
        if total:
            label(left+width*5.5,7.07,'Total' if key=='fail' else 'Pairs (M)',10.3,SLATE)
    for i,(case,split,model,seed) in enumerate(CASES):
        group = data[case,split]
        y = 6.33-.82*i-.16*(i//2)
        if i%2==0:
            ax.hlines(y+.46,.04,20.62,color='#ccd9df',lw=1)
        label(.04,y,model,10.8,INK,True,'left')
        label(2.33,y,seed,10.3,SLATE)
        for left,width,_,key,total in panels:
            ref = float(group[0][key])
            for j,r in enumerate(group):
                v = float(r[key])
                color = SLATE if v==ref else TEAL if v<ref else ORANGE
                x = left+width*(j+.5)
                ax.add_patch(Rectangle((x-width*.48,y-.375),width*.96,.75,
                                       facecolor=color,alpha=.093 if j else .06,lw=0))
                text = f'{v*1000:.2f}' if key=='hard' else f'{v:,.0f}'
                label(x,y,text,10.7,color if j else INK,j==0)
            if total:
                n = int(group[0][total])
                label(left+5.5*width,y,f'{n:,}' if key=='fail' else f'{n/1.e6:.2f}',10.4,SLATE)
    ax.hlines(1.40,.04,20.62,color='#ccd9df',lw=1)
    label(.04,.91,'A switch fails if either chart exceeds 5% error at either endpoint. A pair violates the secant bound when the residual slope is at least 1.',
          10.5,SLATE,False,'left')
    label(.04,.33,'Pair counts use two held-out points in the same chart. Overlapping charts can count the same pair more than once. Totals are fixed within each row.',
          10.5,SLATE,False,'left')
    fig.savefig(dest/'regression_transfer.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
