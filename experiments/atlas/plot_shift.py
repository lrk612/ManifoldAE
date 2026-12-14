"""Signed C1 contributions at the worst post-refit switch endpoints on KS bursts."""
import matplotlib.pyplot as plt

from plot_surface import INK,SLATE,ORANGE,TEAL
from report import HERE,rows
from scale_shift_report import CASES,TAGS


def plot(dest):
    records = [r for r in rows(dest/'scale_changes.csv') if r['split']=='bursts' and r['winner']=='new']
    data = {(r['case'],r['tag']):r for r in records}
    if len(records)!=10 or len(data)!=10:
        raise ValueError('Expected five paired fits per KS model.')
    main = [data[c,t] for c in CASES for t in TAGS[:3]]
    screened = [data[c,t] for c in CASES for t in TAGS[3:]]
    def change(r):
        return float(r['new_c1'])-float(r['old_c1'])
    (track,edge,source,target), = {(r['track'],r['edge'],r['source'],r['target']) for r in main}
    for r in main:
        if (not 0<change(r)<8 or not 0<float(r['shift_c1'])<8
                or float(r['shift_c1'])<=max(abs(float(r[k+'_c1'])) for k in ('source','target','denom'))):
            raise ValueError('Check the peak locations, axis range and dominant contribution.')

    fig = plt.figure(figsize=(16.2,7.3),facecolor='white')
    def text(x,y,s,size=10.6,col=INK,bold=False,ha='left'):
        fig.text(x,y,s,fontsize=size,color=col,weight='semibold' if bold else 'normal',ha=ha,va='center')
    text(.026,.939,'KS bursts    /    Source reconstruction shifts contribute most at all six unscreened C¹ peaks',
         17.4,INK,True)
    text(.027,.88,f'All six unscreened fits peak on burst {track}, edge {edge}, from chart {source} to chart {target}. '
         'Each row compares the refit with the screened encoder at the same endpoint and direction.',10.9,SLATE)

    left,width,bottom,height = .452,.218,.325,.416
    ax = fig.add_axes((left,bottom,width,height))
    ax.set(xlim=(0,8),ylim=(-.5,5.5),xticks=range(0,9,2),yticks=[])
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dce5eb',lw=.9)
    ax.tick_params(colors=SLATE,length=0,pad=6,labelsize=9.8)
    lo,hi = (.025-left)/width,(.975-left)/width
    ax.axhspan(-.5,2.5,xmin=lo,xmax=hi,lw=0,color='#f4f8fa',clip_on=False,zorder=-2)
    for y in (-.5,2.5,5.5):
        ax.axhline(y,xmin=lo,xmax=hi,color='#cddae2',lw=.95,clip_on=False)
    text(.026,.816,'Unscreened decoder refits',12.3,INK,True)
    text(left,.816,'Shift contribution',11.8,ORANGE,True)
    text(.6,.816,'│  Net change in C¹',10.9,INK,True)
    text(.78,.816,'Other signed contributions',12.2,INK,True)
    text(.026,.769,'Model',10,SLATE)
    text(.079,.769,'Fit',10,SLATE)
    cols = (.198,.252,.319,.42,.736,.827,.895,.975)
    headers = ('Frame','Overlap','‖Δy‖','C¹ before → after','Shift','Source slope','Target slope','Divisor')
    for x,s in zip(cols,headers):
        text(x,.769,s,9.8,SLATE,ha='right')
    labels = ('Noise','Noise + C⁰','Noise + C⁰ + C¹')
    for i,r in enumerate(main):
        y = bottom+(5.5-i)*height/6
        if i%3==1:
            text(.026,y,f'KS {1+i//3}',11.3,INK,True)
        text(.079,y,labels[i%3])
        a,b,dist,shift,src,tgt,div = (float(r[k]) for k in
            ('old_c1','new_c1','shift_distance','shift_c1','source_c1','target_c1','denom_c1'))
        ax.barh(5-i,shift,height=.39,color=ORANGE,alpha=.86)
        ax.plot(b-a,5-i,marker='|',ms=18,mew=2.1,color=INK,zorder=3)
        vals = [r['frame'],'Yes' if int(r['in_both']) else 'No',f'{dist:.3f}',f'{a:.3f} → {b:.3f}',
                f'{shift:+.3f}',f'{src:+.3f}',f'{tgt:+.4f}',f'{div:+.3f}']
        for k,(x,s) in enumerate(zip(cols,vals)):
            text(x,y,s,10.6,ORANGE if k==4 else INK,k==4,'right')

    limit = max(abs(change(r)) for r in screened)
    distance = max(float(r['shift_distance']) for r in screened)
    text(.026,.225,'Screened fits',11.2,TEAL,True)
    text(.117,.225,f'At their four post-refit peaks, the largest source displacement was {distance:.5f} '
         f'and the largest absolute change in C¹ error was {limit:.5f}.',10.8)
    text(.026,.153,'Noise denotes the noise covariance penalty. Overlap means both experts are in the candidate set at the observed frame. '
         'Δy is the displacement of the source reconstruction.',10.3,SLATE)
    text(.026,.105,'The shift term measures how the target derivative changes when evaluated at the new source reconstruction. '
         'The divisor is the norm of the source decoder Jacobian.',10.3,SLATE)
    text(.026,.057,'The four terms sum to the change in relative C¹ error before rounding. '
         'This fixed-order decomposition describes individual peaks. All indices start at zero.',10.3,SLATE)
    fig.savefig(dest/'scale_changes.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
