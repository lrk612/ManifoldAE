"""Paired generation draws and held-out chart diagnostics for encoder and decoder updates."""
import math
from statistics import mean

import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator

from plot_surface import INK,SLATE,ORANGE,TEAL
from report import HERE,rows


CASES = dict(ks='KS 1',ksd='KS 2',l8='Lorenz K8',l23='Lorenz K23')
METHODS = [('regression','base','Base',SLATE),('regression','noise_cov','Decoder',ORANGE),
           ('observed','raw_safe','Encoder','#406aa8'),('refit','raw_noise_cov','Both',TEAL)]
SEEDS = ('9101','9102','9103','9104')


def paired(dest):
    def index(prefix,file):
        data = {}
        for r in rows(dest/f'{prefix}_{file}.csv'):
            if r.get('policy','hermite')!='hermite':
                continue
            key = r['case'],r['tag'],r.get('seed',r.get('split'))
            if key in data:
                raise ValueError(f'Duplicate {prefix} {file} {key}')
            data[key] = r
        return data
    files = {p:[index(p,f) for f in ('scores','boundary','draws')]
             for p in ('regression','observed','refit')}
    out = []
    for case in CASES:
        splits = ('bursts',) if case.startswith('ks') else ('20261218','20261225')
        counts = {}
        def values(source,tag):
            return [float(files[source][2][case,tag,s]['soft_w1']) for s in SEEDS]
        for a,b,anchor in [('regression','observed','base'),('observed','refit','raw_safe')]:
            if not all(math.isclose(x,y,abs_tol=1.e-8) for x,y in zip(values(a,anchor),values(b,anchor))):
                raise ValueError(f'Changed generation control for {case} {anchor}')
        base = values('regression','base')
        for prefix,tag,*_ in METHODS:
            scores,boundary,_ = files[prefix]
            tests = [scores[case,tag,s] for s in splits]
            ties = [boundary[case,tag,s] for s in splits]
            for s,r,b in zip(splits,tests,ties):
                den = r['K'],r['test_pairs'],r['switches'],b['valid']
                if counts.setdefault(s,den)!=den or int(b['valid'])+int(b['interrupted'])!=int(r['switches']):
                    raise ValueError(f'Unpaired chart counts for {case} {s}')
            # The refit archive records deltas against raw_safe. Rebase every draw.
            w = values(prefix,tag)
            delta = [1000*(v-u) for u,v in zip(base,w)]
            pairs,bad = (sum(int(r[k]) for r in tests) for k in ('test_pairs','test_bad'))
            valid,fail = (sum(int(r[k]) for r in ties) for k in ('valid','tie_fail'))
            worst = max(float(r['transition_c1_max']) for r in tests)
            if not (0<=bad<=pairs and 0<=fail<=valid and all(0<=v<math.inf for v in (*w,worst))):
                raise ValueError(f'Invalid measurements for {case} {tag}')
            out.append((delta,mean(w),pairs,bad,valid,fail,worst))
    return out


def plot(dest):
    data = paired(dest)
    fig = plt.figure(figsize=(15,8.4),facecolor='white')
    def text(x,y,s,size=10,color=SLATE,bold=False,right=False):
        fig.text(x,y,s,fontsize=size,color=color,weight='semibold' if bold else 'normal',
                 ha='right' if right else 'left',va='center')

    text(.026,.942,'Encoder and decoder updates on KS and Lorenz',18,INK,True)
    text(.026,.887,'The encoder update adjusts chart coordinates. The decoder refit uses noise covariance. '
         'The combined model adjusts coordinates first. Lower is better.',11)
    panels = [(.025,.184,.184,'','System','Update'),
              (.214,.359,.416,'A    Soft generation','ΔW₁ × 1,000','Mean W₁'),
              (.452,.575,.634,'B    Secant violations','Log (1 + count)','Count'),
              (.668,.749,.815,'C    Hermite ties','Failures','Failed / visible'),
              (.848,.931,.977,'D    Transition C¹','Relative error','Max')]
    axes = []
    for start,end,right,title,unit,number in panels:
        text(start,.812,title,12.6,INK,True)
        text(start,.766,unit)
        text(right,.766,number,right=True)
        ax = fig.add_axes([start,.207,end-start,.537])
        axes.append(ax)
        ax.set_ylim(-.5,15.5)
        ax.set_yticks([])
        ax.spines[:].set_visible(False)
        ax.tick_params(length=0,pad=7,labelsize=9.5,colors=SLATE)
        ax.set_axisbelow(True)
        ax.grid(axis='x',color='#e2e9ef',lw=.8)
        edge = (right-start)/(end-start)
        for i in range(5):
            ax.axhline(4*i-.5,xmax=edge,color='#cddae2',lw=.85,clip_on=False)
        for i in (0,2):
            ax.axhspan(4*i-.5,4*i+3.5,xmax=edge,color='#f4f8fa',lw=0,clip_on=False,zorder=-2)
    names,gen,sec,tie,deriv = axes
    names.set_axis_off()
    gen.axvline(0,color=SLATE,ls='--',lw=1.)
    gen.xaxis.set_major_locator(MaxNLocator(4))
    ticks = (0,10,100,1000,10000)
    sec.set_xticks([math.log1p(v) for v in ticks],['0','10','100','1k','10k'])
    tie.xaxis.set_major_locator(MaxNLocator(3,integer=True))
    deriv.xaxis.set_major_locator(MaxNLocator(3))
    for i,(delta,w,pairs,bad,valid,fail,worst) in enumerate(data):
        y = 15-i
        label,color = METHODS[i%4][-2:]
        yfig = .207+.537*(y+.5)/16
        if i%4==1:
            text(.026,yfig,list(CASES.values())[i//4],11,INK,True)
            text(.026,yfig-.035,f'{pairs/1.e6:.2f}M pairs',9.4)
        text(.184,yfig,label,10.4,color,True,True)
        gen.scatter(delta,[y+.19*(1.5-k) for k in range(4)],s=14,color=color,lw=0,zorder=3)
        for ax,value in [(sec,math.log1p(bad)),(tie,fail),(deriv,worst)]:
            ax.barh(y,value,height=.42,color=color)
        for panel,value in zip(panels[1:],(f'{w:.5f}',f'{bad:,}',f'{fail} / {valid:,}',f'{worst:.3f}')):
            text(panel[2],yfig,value,10.3,INK,right=True)
    gen.margins(x=.09)
    for ax in (sec,tie,deriv):
        ax.set_xlim(left=0)
    text(.026,.119,'A    Dots show changes from the same base draw, with noise seeds 9101–9104 from top to bottom in each row. Numbers show mean W₁ across draws.',10.2)
    text(.026,.079,'B–C    Counts use KS test bursts or the sum over two Lorenz test splits. A within-chart test pair fails when the residual slope reaches or exceeds 1.',10.2)
    text(.026,.039,'C    A visible Hermite tie fails if either chart exceeds 5% reconstruction error.     D    Maximum relative Jacobian error over all switch endpoints.',10.2)
    fig.savefig(dest/'refit.png',dpi=160,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    plot(HERE/'results')
