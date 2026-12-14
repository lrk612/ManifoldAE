"""Plot data for one crossing hidden between samples with no discrete violations."""
import math

import numpy as np
import torch

from connected_fit import inputs
from flow_witness import segment,train_stats
from pilot import OUT
from report import table,rows
from scale_eval import options
from scale_fit import build
from verify import encode


@torch.no_grad()
def run(cfg):
    net,_,x,scale,_,ds = inputs(cfg)
    base = build(net,x,cfg.fit)['base'].double()
    row, = [r for r in rows(OUT/'studyGL/l8/flow.csv')
            if r['tag']=='base' and r['split']=='20270502' and r['solver']=='restart']
    assert row['valid']==row['both_top']=='1' and row['expert']=='7'
    k = int(row['expert'])
    center,std = train_stats(ds)
    pr = torch.as_tensor(ds.projection_matrix,device=x.device).double()
    curves = []
    unit = scale/math.sqrt(x.size(1))
    steps = np.linspace(0.,1.,101)
    for side,key in [('first','u'),('second','v')]:
        index = int(row[side])
        fun = segment(int(row['split']),index,True)
        t = np.r_[steps,float(row[key])]
        pos = (np.stack([fun(i) for i in t])-center)/std
        obs = torch.as_tensor(pos,device=x.device)@pr.T
        h = encode(base,obs)
        z = base.moe.experts[k].encoder(h)
        owner = base.moe.gate(h).argmax(1)
        curves.append((obs*unit,z,owner,t,index))
    # In observation space retain the full separation at the two chosen times.
    a,b = curves
    delta = a[0][-1]-b[0][-1]
    u = delta/delta.norm()
    chord = a[0][-2]-a[0][0]
    v = torch.nn.functional.normalize(chord-u*(chord@u),dim=0)
    origin = .5*(a[0][-1]+b[0][-1])
    # The code plot only translates and rotates the actual two coordinates.
    direction = torch.nn.functional.normalize(a[1][-2]-a[1][0],dim=0)
    rotation = torch.stack([direction,torch.stack([-direction[1],direction[0]])],1)
    records = []
    for obs,z,owner,t,index in curves:
        coord = (z-a[1][-1])@rotation
        visible = (obs-origin)@torch.stack([v,u],1)
        for i,s in enumerate(t):
            records.append(dict(index=index,s=s,root=int(i==len(t)-1),owner=int(owner[i]),
                                x=float(visible[i,0]),y=float(visible[i,1]),
                                a=float(coord[i,0]),b=float(coord[i,1]),
                                z1=float(z[i,0]),z2=float(z[i,1])))
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    table(dest/'path.csv',records)


if __name__=='__main__':
    run(options())
