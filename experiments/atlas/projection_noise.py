"""Test a learned normal field independently of the gate under corrupted training."""
import argparse
import torch

from pilot import OUT,SHAPES,prepare
from normal_field import fit
from overlap_inverse import frame
from report import table
from topology import _mesh


def noise(x,seed):
    gen = torch.Generator().manual_seed(seed)
    eps = torch.randn(x.shape,generator=gen)
    return eps*((x-x.mean(0)).norm()/eps.norm())


def evaluate(model,x,b,normal,perturb):
    def rms(v):
        return float(v.norm()/len(x)**.5)
    dy = torch.stack([torch.func.jvp(model,(x,),(v,))[1] for v in b.unbind(2)],2)
    dn = torch.func.jvp(model,(x,),(normal,))[1]
    # Identity has zero clean and tangent error and unit normal response.
    return dict(clean=rms(model(x)-x),tangent=rms(dy-b)/b.size(2)**.5,
                normal=rms(dn),before=rms(perturb),after=rms(model(x+perturb)-x))


@torch.no_grad()
def run(dest,device):
    dest.mkdir(exist_ok=False,parents=True)
    for name in SHAPES:
        d = 1 if name=='circle' else 2
        ds,raw = prepare(name,1)[:2]
        eps = noise(raw,31)
        # Only evaluation uses the native grid and tangent frame.
        grid,frame0 = _mesh(name,4096 if d==1 else 64)[:2]
        p = torch.as_tensor(ds.projection_matrix,dtype=torch.double)
        test = torch.as_tensor(grid)@p.T
        b = torch.linalg.qr(p@torch.as_tensor(frame0),mode='reduced').Q
        gen = torch.Generator().manual_seed(517)
        n = torch.randn(len(b),p.size(1),1,dtype=b.dtype,generator=gen)
        span = torch.linalg.qr(p,mode='reduced').Q
        native = span@n.squeeze(2).T
        residual = native.T.unsqueeze(2)-b@(b.mT@native.T.unsqueeze(2))
        normal = torch.nn.functional.normalize(residual.squeeze(2),dim=1)
        perturb = .01*noise(test,97)
        records = []
        for level in (0.,.0001,.01):
            z = (raw+level*eps).double()
            center = z.mean(0)
            radius = (z-center).norm()/len(z)**.5
            cloud = ((z-center)/radius).to(device)
            tangent,r = frame(cloud,d)
            for scale in (1.,3.,6.):
                model = fit(cloud,tangent,r,1,scale)
                metrics = evaluate(model,((test-center)/radius).to(device),b.to(device),
                                   normal.to(device),(perturb/radius).to(device))
                records.append(dict(name=name,seed=1,noise=level,band=scale,d=d,n=len(test),**metrics))
                print(name,level,scale,metrics['normal'],metrics['after'],flush=True)
        table(dest/(name+'.csv'),records)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dest')
    parser.add_argument('--device',default='cuda')
    cfg = parser.parse_args()
    torch.set_num_threads(1)
    run(OUT/cfg.dest,cfg.device)
