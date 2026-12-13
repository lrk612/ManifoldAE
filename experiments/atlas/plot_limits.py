"""Compare worst point and neighborhood errors on fixed evaluation graphs."""
import csv
from pathlib import Path

from matplotlib import pyplot as plt
from matplotlib.ticker import FixedLocator,FormatStrFormatter
import numpy as np

ROOT = Path(__file__).resolve().parent/'results'


def draw():
    with (ROOT/'graph_limit.csv').open() as f:
        data = {(r['name'],r['tag']):r for r in csv.DictReader(f)}
    cases = [(s,'matched12',s.title()) for s in ('circle','sphere','torus','mobius','klein')]
    cases[3] = ('mobius','matched12','Möbius')
    # 已保存的平面行波诊断与四核螺旋波保留各自的数据标识。
    fhn = (('fhn', 'matched', 'FHN') if ('fhn', 'matched') in data
           else ('fhn_stable', 'matched', 'FHN (plane wave)'))
    cases += [('ks','matched','KS'),('lo','matched','LO'),fhn,
              ('cylinder','matched','Cylinder')]
    cases += [('lorenz',f'risk{i}/r0',f'Lorenz   K{k}') for i,k in ((3,8),(0,22),(1,23),(2,30))]
    rows = [data[s,t] for s,t,_ in cases]
    y = np.arange(len(rows))+.45*(np.arange(len(rows))>=5)+.45*(np.arange(len(rows))>=9)
    fig,ax = plt.subplots(figsize=(10.4,6.8),layout='constrained')
    ax.set_xscale('log')
    ax.set_xlim(.001,1.1)
    ax.set_ylim(y[-1]+.8,-.85)
    ax.set_yticks(y,[s for _,_,s in cases])
    ax.xaxis.set_major_locator(FixedLocator([.001,.002,.005,.01,.02,.05,.1,.2,.5,1.]))
    ax.xaxis.set_major_formatter(FormatStrFormatter('%g'))
    ax.set_axisbelow(True)
    ax.set_facecolor('#fbfcfe')
    ax.grid(axis='x',color='#e1e8ee')
    ax.axvspan(.05,1.1,color='#ffedda',alpha=.47)
    ax.axvline(.05,ls='--',lw=1.25,color='#994317')
    ax.spines[:].set_visible(False)
    ax.tick_params(axis='both',which='both',length=0,labelsize=10,pad=8,colors='#223649')
    for i in (4,8):
        ax.axhline((y[i]+y[i+1])/2,color='#c3cfda',lw=1.)
    for key,title,offset,color,marker in [
        ('single_floor','Best per point',-.23,'#606d83','o'),
        ('graph_floor','Best with neighbors',0.,'#00837a','D'),
        ('actual_max','Learned gate with neighbors',.23,'#c24e15','s')]:
        x = np.array([float(r[key]) for r in rows])
        ax.scatter(x,y+offset,s=28,color=color,marker=marker,label=title,zorder=3)
    ax.legend(loc='lower left',bbox_to_anchor=(0,1.01),ncol=3,frameon=False,
              handletextpad=.3,columnspacing=1.4,fontsize=10.5)
    ax.set_xlabel('Worst normalized error     /     tolerance = 0.05',labelpad=10,color='#25364c')
    fig.savefig(ROOT/'graph_limit.png',dpi=150)
    plt.close(fig)


if __name__=='__main__':
    draw()
