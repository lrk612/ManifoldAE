"""Refine weak orientation probes on the same observation-fitted patches."""
from copy import deepcopy

import numpy as np
import torch

from basin_fit import arguments,key,model
from basin_scan import source
from basin_tangent_eval import recheck
from echo_head import check,restore
from echo_rank import frames,patches,representation,train
from origin_fit import digest
from pilot import OUT,save_state
from report import rows,table


def polar_points(x,b,radius,coef):
    d = b.shape[1]
    angle = 2*np.pi*np.arange(48)/48
    unit = np.stack([np.cos(angle),np.sin(angle)],1) if d==2 else np.array([[1.],[-1.]])
    t = np.concatenate([r*unit for r in np.arange(1,17)/20.])
    i,j = np.triu_indices(d)
    curve = coef[:,d:]
    basis = b+coef[:,:d]
    y = t@basis+(t[:,i]*t[:,j])@curve
    deriv = t[:,i,None]*np.eye(d)[j]+t[:,j,None]*np.eye(d)[i]
    jac = basis[:,None]+np.einsum('skd,nkf->nsdf',deriv,curve)
    u,_,v = np.linalg.svd(jac,full_matrices=False)
    return x[:,None]+radius[:,None,None]*y,u@v


class Focus:
    def __init__(self,x,d,margin):
        self.x,self.d,self.margin = x.numpy(),d,margin
        self.cache = None

    def __call__(self,net,k,ids,orient):
        if self.cache is None:
            basis = frames(self.x,self.d)
            self.cache = (self.x,basis,*patches(self.x,basis))
        p,b = polar_points(*(array[ids.numpy()] for array in self.cache))
        h,dh,gap = representation(net,torch.from_numpy(p),torch.from_numpy(b))
        mask = gap[:,:,k]<self.margin
        linear,act,_ = net.moe.experts[k].encoder
        slope = torch.sigmoid(act.beta*linear(h[mask]))
        return (dh[mask]@linear.weight.T)*slope[:,None,:],orient[:,None].expand_as(mask)[mask]


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    stem = key(name,data_seed,seed,mode,trial)
    base = model(OUT/'basinFit'/stem,name).double()
    folder = OUT/tag/stem
    folder.mkdir(exist_ok=False,parents=True)
    x = source(name,data_seed).high.contiguous()
    ref = [r for r in rows(OUT/'echoHead'/stem/'training.csv') if r['arm']=='ring']
    if len(ref)!=base.moe.n_experts or any(r['observations']!=digest(x) for r in ref):
        raise ValueError('Missing ring training rows')
    if not any(r.get('before') and float(r['before'])<.25 for r in ref):
        raise ValueError('No chart requires refinement')
    stats = []
    d = base.moe.experts[0].encoder[-1].out_features
    for arm,margin in [('dense',.5),('buffer',.75)]:
        net = deepcopy(base)
        records = train(net,x.double(),refine=Focus(x,d,margin))
        changed = check(base,net)
        meta = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,arm=arm,
                    observations=digest(x),gate=ref[0]['gate'],changed=changed)
        save_state(folder/(arm+'.pth'),dict(experts=net.moe.experts.state_dict(),stem=stem,arm=arm))
        fresh = restore(folder,name,arm)
        torch.testing.assert_close(net.state_dict(),fresh.state_dict(),rtol=0,atol=0)
        stats.extend(dict(**meta,**r) for r in records)
    table(folder/'training.csv',stats)
    if name in ('torus','klein','mobius'):
        for arm in ('dense','buffer'):
            path = folder/arm
            path.mkdir()
            with torch.enable_grad():
                recheck(restore(folder,name,arm),base,path,name,data_seed,seed,mode,trial,arm)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
