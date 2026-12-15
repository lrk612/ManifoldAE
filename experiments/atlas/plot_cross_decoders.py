"""Hold assignments fixed and compare the cost of reducing transition errors."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.lines import Line2D

from cross_report import ARMS, NAMES
from report import rows


LABELS = ('Circle','Sphere','Torus','Möbius','Klein')
COLORS = ('#48769e','#d17f31','#007968','#9264a0','#bc4e4a')


def plot(root):
    geo = rows(root/'cross_geometry.csv')
    domain = [r for r in rows(root/'cross_domain.csv') if r['grid']=='192' and r['region']=='band']
    fig,axes = plt.subplots(2,2,figsize=(12.8,8.7))
    fig.subplots_adjust(left=.08,right=.98,bottom=.08,top=.778,hspace=.40,wspace=.21)
    fig.text(.04,.943,'Can inverse maps agree without moving the gate?',fontsize=19,
             color='#17334a',weight='bold')
    fig.text(.04,.90,'Mean of three training seeds per system. Each point uses the same chart assignments as its starting model.',
             color='#40556b',fontsize=11)
    handles = [Line2D([],[],lw=2,marker='o',color=c,label=s) for c,s in zip(COLORS,LABELS)]
    fig.legend(handles=handles,frameon=False,ncol=5,bbox_to_anchor=(.03,.884),loc='upper left')
    for ax,(title,field) in zip(axes.flat,[
        ('Clean reconstruction  ·  Soft NRMSE','soft'),
        ('Derivative mismatch at switches  ·  P95','seam_c1_p95'),
        ('Derivative mismatch after transfer  ·  P95','seam_transition_c1_p95'),
        ('Destination outside candidate band  ·  %','outside')]):
        ax.set_title(title,loc='left',color='#17334a',weight='bold',fontsize=12,pad=11)
        ax.set_xticks(range(5),['Start','Continue','+ position','+ derivative','+ margin'])
        ax.grid(axis='y',color='#dfe6eb')
        ax.set_axisbelow(True)
        ax.tick_params(length=0,pad=7,labelsize=10,colors='#40556b')
        for side in ax.spines.values():
            side.set_visible(False)
        source = domain if field=='outside' else geo
        def measure(row):
            if field=='outside':
                return 100*float(row[field])/int(row['checks'])
            return float(row[field])
        for j,name in enumerate(NAMES):
            avg = []
            for arm in ('start',*ARMS):
                v = [measure(r) for r in source if r['arm']==arm and r['name']==name and r['seed']!='29']
                if len(v)!=3 or not np.isfinite(v).all():
                    raise ValueError((field,arm,name))
                avg.append(np.mean(v))
            ax.plot(range(5),avg,color=COLORS[j],lw=2,marker='o',ms=6,mec='white',mew=.7)
        ax.set_ylim(bottom=0)
        ax.set_xlim(-.16,4.16)
        ax.yaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.4g}'))
    fig.savefig(root/'cross_decoders.png',dpi=140)
    plt.close(fig)


if __name__=='__main__':
    plot(Path(__file__).resolve().parent/'results')
