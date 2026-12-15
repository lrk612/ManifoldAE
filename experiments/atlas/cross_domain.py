"""Separate failures on the overlap band from failures at actual Top1 seams."""
import argparse
import torch

from cross_derivative import ARMS, EXTRA, ordered, feature
from pilot import OUT, SHAPES, load
from report import rows, table
import topology
import transition


def checks(net,x,pairs,radius):
    """For each i -> j, test j at psi_i(phi_i(x)), retaining the worst point."""
    row,i,j = pairs.T
    if len(row)==0:
        raise ValueError('No transition probes')
    points = x[row]
    def score(t):
        return net.moe.gate(feature(net,t))
    def gap(t):
        s = score(t)
        return s.amax(1)-s.gather(1,j[:,None]).squeeze(1)
    def decode(a,ids):
        result = torch.empty_like(a)
        for k in ids.unique().tolist():
            use = ids==k
            h = feature(net,a[use])
            result[use] = net.autoencoder.decode(net.moe.experts[k](h)[0])
        return result
    before = gap(points)
    y = decode(points,i)
    after = gap(y)
    outside = after>=.5
    direct = decode(points,j)
    across = decode(y,j)
    err = (across-points).norm(dim=1)/radius
    err0 = (direct-points).norm(dim=1)/radius
    if not torch.isfinite(torch.stack((before,after,err,err0))).all():
        raise ValueError('Undefined diagnostic')
    worst = int(after.argmax())
    return dict(checks=len(row),outside=int(outside.sum()),core=int((before<=.25).sum()),
                core_exit=int(((before<=.25)&outside).sum()),outer=int((before>.4).sum()),
                outer_exit=int(((before>.4)&outside).sum()),direct_bad=int((err0>.05).sum()),
                across_bad=int((err>.05).sum()),both_bad=int(((err>.05)&outside).sum()),
                across_p95=float(err.quantile(.95)),across_max=float(err.max()),
                max_gap=float(after[worst]),before=float(before[worst]),row=int(row[worst]),
                src=int(i[worst]),dst=int(j[worst]),worst_gap_error=float(err[worst]))


@torch.no_grad()
def audit(tag,source,guard,name,seed):
    path = OUT/tag/f'{name}_{seed}_domain.csv'
    path.parent.mkdir(exist_ok=True,parents=True)
    if path.exists():
        raise FileExistsError(path)
    ref = rows(OUT/source/f'{name}_{seed}_train.csv')[0]
    data_seed = int(ref['data_seed'])
    original = load(name,ref['source']).double()
    projection = topology.ManifoldDataset(name,high_dim=64,seed=data_seed).projection_matrix
    obs = torch.from_numpy(projection.T).double()
    models = {'start':original}
    for arm in ARMS+EXTRA:
        root = source if arm in ARMS else guard
        net = load(name,f'{root}/{arm}/s{seed}').double()
        for k,v in net.state_dict().items():
            if '.decoder.' not in k and not torch.equal(v,original.state_dict()[k]):
                raise ValueError('Unpaired partition')
        models[arm] = net
    records = []
    for grid in (96,192):
        mesh = topology._mesh(name,grid**2 if name=='circle' else grid)
        x = torch.from_numpy(mesh[0]@projection.T)
        use = torch.cat([original.moe.gate(feature(original,a)) for a in x.split(1024)])
        pairs = ordered(use)
        radius,q,a,b,third,width = transition._boundaries(original,name,obs,grid)
        if not len(q):
            raise ValueError('No seam on this mesh')
        sites = transition._native(name,q)@obs
        ids = torch.arange(len(q)).repeat(2)
        switches = torch.stack((ids,torch.cat((a,b)),torch.cat((b,a))),1)
        for region,points,directions in [('band',x,pairs),('tie',sites,switches)]:
            for arm,net in models.items():
                record = checks(net,points,directions,radius)
                records.append(dict(name=name,seed=seed,data_seed=data_seed,arm=arm,grid=grid,
                                    region=region,third=third,width=width,**record))
        print(name,seed,grid,[r['outside'] for r in records[-10:]],flush=True)
    table(path,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('guard')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    audit(args.tag,args.source,args.guard,args.name,args.seed)
