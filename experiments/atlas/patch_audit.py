"""Check radial charts on ordered, unshuffled frames without using order for fitting."""
import argparse
import math
from pathlib import Path

import torch

from pilot import OUT,ROOT
from coverage_probe import checkpoint
from patch_model import Model
from patch_eval import tracks
from patch_run import data
from report import table
from verify import encode


def derivatives(net,x,closed):
    # The unit tangent here is exact on the projected circle. On a trajectory
    # it measures sensitivity along an estimated direction of motion only.
    v = x.roll(-1,0)-x.roll(1,0)
    if not closed:
        v[0],v[-1] = x[1]-x[0],x[-1]-x[-2]
    v = torch.nn.functional.normalize(v,dim=1)
    def forward(q):
        h = encode(net,q)
        z = torch.cat([e.encoder(h) for e in net.moe.experts],1)
        y = torch.stack([net.autoencoder.decode(e.decoder(z[:,k:k+1]))
                         for k,e in enumerate(net.moe.experts)],1)
        return z,y
    dz,error = [],[]
    for u,w in zip(x.split(64),v.split(64)):
        _,(a,b) = torch.func.jvp(forward,(u,),(w,))
        dz.append(a)
        error.append((b-w[:,None]).norm(dim=2))
    return torch.cat(dz),torch.cat(error)


def secants(x,r,z):
    pairs,bad,flat,peak = 0,0,0,0.
    for i in range(0,len(x),256):
        sl = slice(i,i+256)
        dx = torch.cdist(x[sl],x[i:])
        keep = (dx>1.e-10).triu(1)
        dx.masked_fill_(~keep,torch.inf)
        ratio = torch.cdist(r[sl],r[i:])/dx
        slope = (z[sl,None]-z[None,i:]).abs()/dx
        pairs += int(keep.sum())
        bad += int((ratio>=1).sum())
        flat += int(((slope<=1.e-10)&keep).sum())
        peak = max(peak,float(ratio.max()))
    return pairs,bad,flat,peak


@torch.no_grad()
def audit(net,x,scale,closed):
    h = torch.cat([encode(net,v) for v in x.split(128)])
    g = net.moe.gate(h)
    z = torch.cat([e.encoder(h) for e in net.moe.experts],1)
    support = g.amax(1,keepdim=True)-g<.5
    owner = g.argmax(1)
    unit = scale/math.sqrt(x.shape[1])
    dz,err = derivatives(net,x,closed)
    records = []
    hard = x.new_empty(len(x))
    for k,mask in enumerate(support.T):
        # Decode only one candidate domain at a time for large native fields.
        branch = net.moe.experts[k]
        f = branch.decoder(z[mask,k:k+1])
        pred = torch.cat([net.autoencoder.decode(v) for v in f.split(128)])
        obs = x[mask]
        r = pred-obs
        pairs,bad,flat,peak = secants(obs,r,z[mask,k])
        hard[owner==k] = r[owner[mask]==k].norm(dim=1)*unit
        def ranges(v):
            return float(v.min()),float(v.median()),float(v.max())
        lo,mid,hi = ranges(dz[mask,k].abs()/unit)
        # Re-encode the same branch at its own reconstruction.
        code = torch.cat([net.moe.experts[k].encoder(encode(net,q)) for q in pred.split(128)])
        back = (code[:,0]-z[mask,k]).abs()
        rec = dict(expert=k,n=int(mask.sum()),pairs=pairs,bad=bad,flat=flat,rho=peak,
                   derivative_min=lo,derivative_median=mid,derivative_max=hi,
                   near_zero=int((dz[mask,k].abs()/unit<=1.e-8).sum()),
                   sign_minority=min(int((dz[mask,k]<0).sum()),int((dz[mask,k]>0).sum())),
                   inverse_p95=float(err[mask,k].quantile(.95)),inverse_max=float(err[mask,k].max()),
                   cycle_max=float(back.max()),worst=float(r.norm(dim=1).max()*unit))
        records.append(rec)
        del pred,obs,r
    return records,torch.cat([g,z,hard[:,None]],1).cpu()


def run(cfg):
    folder = OUT/cfg.tag
    dest = folder/'audit.csv'
    if dest.exists():
        raise FileExistsError(dest)
    early,_,info,center,scale = data(cfg)
    seq,factor = tracks(cfg.name,info,center,scale)
    part = 'full' if cfg.name=='lo' else 'test'
    rows = []
    for key in ('geometry','denoise'):
        ck = checkpoint(folder/(key+'.pth'))
        if ck['name']!=cfg.name:
            raise ValueError('Dataset mismatch.')
        net = Model.restore(early,ck).to(cfg.device).double().eval()
        x = seq[part].to(device=cfg.device,dtype=torch.double)
        records,trace = audit(net,x,factor,cfg.name=='circle')
        rows.extend(dict(name=cfg.name,tag=cfg.tag,split=part,variant=key,**r) for r in records)
        if key=='denoise':
            labels = trace[:,:2].argmax(1)
            ids = set(range(0,len(trace),max(1,len(trace)//700)))
            for i in torch.where(labels.diff()!=0)[0].tolist():
                ids.update((i,i+1))
            ids.add(len(trace)-1)
            table(folder/'trace.csv',[dict(i=i,logit0=float(trace[i,0]),logit1=float(trace[i,1]),
                  z0=float(trace[i,2]),z1=float(trace[i,3]),hard=float(trace[i,4])) for i in sorted(ids)])
        print(key,records,flush=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('name',choices=('lo','cylinder','circle'))
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
