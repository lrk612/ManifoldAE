"""Evaluate observation-only coordinate fits on independent analytic meshes."""
import copy
import torch

from code_transport import Fit,TAGS,install
import direction_mesh
import junction
import observed_step
from spatial_fit import margins
from verify import encode


@torch.no_grad()
def build(net,x):
    ref = observed_step.variants(net,x)[0]['raw_safe']
    variants = junction.models(ref)
    precise = copy.deepcopy(ref).double()
    u = x.double()
    radius = (u-u.mean(0)).norm()/len(u)**.5
    h = torch.cat([encode(precise,p) for p in u.split(512)])
    use = margins(precise,h)>0
    logs,maps = [],{tag:[] for tag in TAGS}
    for k,e in enumerate(precise.moe.experts):
        keep = use[:,k]
        points = u[keep]
        fit = Fit(precise,e,points,h[keep],len(points),.05*radius,x.dtype)
        layers,records = fit.fit()
        for tag in TAGS:
            maps[tag].append(layers[tag].to(x))
            logs.append(dict(tag=tag,expert=k,n=len(points),**records[tag]))
    for tag in TAGS:
        variants[tag] = install(ref,maps[tag])
    return variants,logs


if __name__=='__main__':
    direction_mesh.main(build)
