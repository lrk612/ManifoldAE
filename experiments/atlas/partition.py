"""Smooth reconstruction by a partition of unity supported in the candidate charts."""
import argparse
import math
import torch
from torch import nn

from pilot import OUT, SHAPES, load, prepare
from analytic import analytic
from transition import _native, _derivative
from learn import experts
from report import table
from generate import score
from core import phase2
from manifolds.run import EVAL_SEED, SAMPLES


def weights(logits,margin=.5):
    k = logits.shape[-1]
    if k==0 or not (math.isfinite(margin) and margin>0):
        raise ValueError('Need at least one chart and a finite positive margin.')
    if k==1:
        return torch.ones_like(logits)
    tau = margin/(4*math.log(k))
    bound = tau*torch.logsumexp(logits/tau,dim=-1,keepdim=True)
    # The best expert has bound - logit <= margin/4, hence weight 1
    # before normalization. Each cutoff has zero derivative at both ends.
    t = ((logits-bound+margin)/(.75*margin)).clamp(0,1)
    w = t.square()*(3-2*t)
    return w/w.sum(-1,keepdim=True)


class FeatureMix(nn.Module):
    """Explicit ablation only. Standard Soft always decodes the experts separately."""
    def __init__(self,net):
        super().__init__()
        self.autoencoder = net.autoencoder
        self.moe = net.moe

    def forward(self,xt,t,hard=False):
        h = self.autoencoder.encode(xt,t)
        if hard:
            return self.moe(h,hard=True,decode=self.autoencoder.decode)
        f,w = self.moe.expert_outputs(h)
        return self.autoencoder.decode((f*w[...,None]).sum(1)),w[...,None]


class Partition(FeatureMix):
    weighting = staticmethod(weights)

    def forward(self,xt,t,hard=False):
        h = self.autoencoder.encode(xt,t)
        logits = self.moe.gate(h)
        w = self.weighting(logits)
        f,_ = experts(self.moe,h)
        y = self.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
        return (w[...,None]*y).sum(1),w[...,None]


@torch.no_grad()
def compare(net,name,ds,n,extra=None):
    d = 1 if name=='circle' else 2
    params = (torch.arange(n*n,dtype=torch.double)[:,None]+.5)/(n*n)
    if d==2:
        r = (torch.arange(n,dtype=torch.double)+.5)/n
        params = torch.cartesian_prod(r,r)
    obs = torch.from_numpy(ds.projection_matrix.T).double()
    model = analytic(net.cpu().double().eval())
    def all_outputs(x):
        h = model.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))
        score = model.moe.gate(h)
        f,_ = experts(model.moe,h)
        y = model.autoencoder.decode(f.flatten(0,1)).unflatten(0,score.shape)
        p = score.softmax(1)[...,None]
        feature = model.autoencoder.decode((f*p).sum(1))
        glued = (weights(score)[...,None]*y).sum(1)
        values = [feature,glued,(p*y).sum(1)]
        if extra is not None:
            values.append((extra(score)[...,None]*y).sum(1))
        return torch.stack(values,1)
    features,errors,slopes,collars = [],[],[],[]
    for q in params.split(1024):
        basis = torch.eye(d,dtype=q.dtype).expand(len(q),-1,-1)
        x,dx = _derivative(lambda u:_native(name,u)@obs,q,basis)
        tangent = torch.linalg.qr(dx,mode='reduced')[0]
        y,dy = _derivative(all_outputs,x,tangent)
        logits = model.moe.gate(model.autoencoder.encode(.99*x,x.new_full((len(x),1),.99)))
        collars.append(((logits.amax(1,keepdim=True)-logits)<.5).sum(1)>1)
        features.append(x)
        errors.append((y-x[:,None]).norm(dim=2))
        slopes.append((dy-tangent[:,None]).square().sum((2,3)).div(d).sqrt())
    x = torch.cat(features)
    r = (x-x.mean(0)).square().sum(1).mean().sqrt()
    mask = torch.cat(collars)
    kinds = ['feature','partition','output']
    if extra is not None:
        kinds.append(extra.__name__)
    for i,kind in enumerate(kinds):
        err = torch.cat(errors)[:,i]/r
        dev = torch.cat(slopes)[:,i]
        yield dict(name=name,kind=kind,grid=n,collar=int(mask.sum()),
                   nrmse=float(err.square().mean().sqrt()),maximum=float(err.max()),
                   tangent_rms=float(dev.square().mean().sqrt()),tangent_max=float(dev.max()),
                   collar_p95=float(dev[mask].quantile(.95)) if mask.any() else None)


def run(tag,name,n,device):
    ds,_,truth,_,_ = prepare(name,1)
    net = load(name,tag).eval()
    if net.data_seed!=1:
        raise ValueError('Use calibration models with the common projection.')
    if not getattr(net,'switch_time',None):
        raise ValueError('Supply a calibrated model.')
    # All three samplers retain the training activation and identical initial noise.
    rng = torch.Generator().manual_seed(EVAL_SEED)
    initial = torch.randn(SAMPLES,64,generator=rng).to(device)
    results = []
    for model,kind in [(FeatureMix(net),'feature'),(Partition(net),'partition'),(net,'output')]:
        val = phase2.sample(model.to(device),ds,num_samples=SAMPLES,steps=100,
                            t_speciation=net.switch_time,initial_noise=initial)[0]
        results.append(score(tag,name,kind,ds,truth.numpy(),val.cpu().numpy()))
    rows = []
    for row,r in zip(compare(net,name,ds,n),results):
        rows.append(dict(tag=tag,**row,w1=r['w1'],support_dist=r['support']))
        print(rows[-1],flush=True)
    table(OUT/tag/f'partition_{name}_{n}.csv',rows)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SHAPES)
    p.add_argument('--n',type=int,default=128)
    p.add_argument('--device',default='cuda')
    cfg=p.parse_args()
    torch.set_num_threads(1)
    for name in cfg.names:
        run(cfg.tag,name,cfg.n,cfg.device)
