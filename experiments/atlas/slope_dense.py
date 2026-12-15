"""Dense Lorenz audit for one frozen metric gate. ODE information is evaluation-only."""
from copy import deepcopy

import numpy as np
import torch

import span_flow as flow
from echo_gate import Echo
from verify import encode


# Cache the physical solution and normalized native grid only. Never retain a model.
_cache = {}


def cached(ds,split):
    key = (split,getattr(ds,'train_seed',20261207),flow.digest(ds.high),
           np.asarray(ds.projection_matrix).tobytes(),np.asarray(getattr(ds,'stats',())).tobytes())
    if key not in _cache:
        tracks = flow.Tracks(ds,split)
        native = tracks.grid(16)
        torch.testing.assert_close(native[:,::16]@tracks.projection,tracks.original,atol=2.e-6,rtol=2.e-6)
        if len(_cache)>=3:
            _cache.pop(next(iter(_cache)))
        _cache[key] = tracks,native,flow.digest(native)
    return _cache[key]


class Dense:
    """Evaluate the original DOP853 dense polynomials in parallel during bisection."""
    def __init__(self,tracks,device):
        self.tracks = tracks
        self.projection = tracks.projection.to(device)
        self.mean,self.sd = [torch.as_tensor(a,dtype=torch.double,device=device)
                             for a in (tracks.mean,tracks.sd)]
        # Disjoint search intervals. Only segment lookup sees the artificial offset.
        parts = [(k,b) for k,p in enumerate(tracks.paths) for b in p.sol.interpolants]
        def pack(values):
            return torch.as_tensor(np.stack(values),dtype=torch.double,device=device)
        self.ends = pack([64*k+b.t for k,b in parts])
        self.steps = pack([(b.t_old,b.h) for _,b in parts])
        self.start = pack([b.y_old for _,b in parts])
        self.coef = pack([b.F for _,b in parts])

    def at(self,path,frame,velocity=False):
        if velocity:
            # Independently re-evaluate each final root and physical velocity using SciPy.
            x,v = self.tracks.at(path.cpu(),frame.cpu(),True)
            return x.to(frame.device),v.to(frame.device)
        time = 20.+.01*frame
        i = torch.searchsorted(self.ends,time+64*path)
        t,h = self.steps[i].T
        q = ((time-t)/h)[:,None]
        y = 0.
        for j,f in enumerate(reversed(self.coef[i].unbind(1))):
            y = (y+f)*(q if j%2==0 else 1-q)
        return ((y+self.start[i]-self.mean)/self.sd)@self.projection


def brackets(win):
    # Keep the original ID for comparisons even when a 4x-only bracket was removed.
    items,layers = flow.brackets(win)
    used = torch.cat([layers[n][0] for n in (1,16)]).unique(sorted=True)
    levels = {}
    for n in (1,16):
        ids,info = layers[n]
        levels[n] = torch.searchsorted(used,ids),info
    return items[used],levels,used


@torch.no_grad()
def evaluate(net,ds,w,scale,radius,split,device='cuda'):
    """Match span_flow.audit on the two endpoint resolutions, without the prior arm."""
    if isinstance(net.moe.gate,Echo):
        raise ValueError('Pass the original gate before installing the fitted metric')
    tracks,native,identity = cached(ds,split)
    device = torch.device(device)
    model = deepcopy(net).to(device=device,dtype=torch.double).eval().requires_grad_(False)
    weight,scale = [torch.as_tensor(t,dtype=torch.double,device=device) for t in (w,scale)]
    radius = float(radius)
    parents = flow.lineage(model.moe.gate,len(model.moe.experts)).to(device)
    gate = Echo(model,weight,scale,'metric')
    original = tracks.original.flatten(0,1).to(device)
    old = torch.cat([gate(encode(model,x)).argmax(1) for x in original.split(512)])
    projection = tracks.projection.to(device)
    batch = 2048 if device.type=='cuda' else 512
    blocks = (v@projection for v in native.flatten(0,1).to(device).split(batch))
    _,s,e = flow.read(model,blocks,weight,radius)
    scores,err = (v.reshape(*native.shape[:2],-1) for v in (s,e))
    win = scores.argmax(2)
    rounding = int((win[:,::16].flatten()!=old).sum())
    items,levels,source = brackets(win.cpu())
    dense = Dense(tracks,device)
    records = flow.ties(model,dense,gate,parents,radius,items.to(device))
    labels = [[] for _ in records]
    summary = []
    for n,(ids,info) in levels.items():
        stride = 16//n
        row,_,_ = flow.inspect(scores[:,::stride],err[:,::stride],parents)
        if row['switches']!=len(ids):
            raise ValueError('Unpaired switches')
        row.update(arm='metric',grid=n,states=identity,rounding_changes=rounding,
                   **info,**flow.summarize(records,ids))
        summary.append(row)
        for i in ids.tolist():
            labels[i].append(str(n))
    events = [dict(arm='metric',id=i,span_id=j,levels=' '.join(labels[i]),**v)
              for i,(j,v) in enumerate(zip(source.tolist(),records))]
    return summary,events
