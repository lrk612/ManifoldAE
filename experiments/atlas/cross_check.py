"""Audit the same neural transition maps before and after decoder-only training."""
import argparse
import torch

from cross_derivative import ARMS, EXTRA, feature, ordered
from origin_geometry import geometry
from pilot import OUT, SHAPES, load
from report import rows, table
from step_overlap import overlap
from topology import _mesh, ManifoldDataset
import verify


@torch.no_grad()
def inspect(net,name,data_seed,n=96):
    row = geometry(net,name,data_seed,n)
    projection = ManifoldDataset(name,high_dim=64,seed=data_seed).projection_matrix
    x = torch.from_numpy(_mesh(name,n*n if name=='circle' else n)[0]@projection.T)
    logits = net.moe.gate(feature(net,x))
    if ((logits.amax(1,keepdim=True)-logits)==.5).any():
        raise ValueError('Threshold tie')
    result = overlap(net,x)
    if result['ordered_pairs']!=len(ordered(logits)):
        raise AssertionError('Inconsistent number of checks')
    row.update(result)
    row.update(verify.evaluate(net,x))
    return row


def check(folder,tag,name,seed):
    src = OUT/tag
    dest = OUT/folder/f'{name}_{seed}_eval.csv'
    dest.parent.mkdir(exist_ok=True,parents=True)
    if dest.exists():
        raise FileExistsError(dest)
    meta = rows(src/f'{name}_{seed}_train.csv')
    arms = tuple(r['arm'] for r in meta)
    if arms not in (ARMS,EXTRA) or any(
        len({r[k] for r in meta})!=1 for k in meta[0] if k!='arm'):
        raise ValueError('Unpaired controls')
    key = meta[0]['source']
    data_seed = int(meta[0]['data_seed'])
    ref = load(name,key)
    stats = []
    for arm in (('start',*ARMS) if arms==ARMS else arms):
        net = load(name,key if arm=='start' else f'{tag}/{arm}/s{seed}')
        if net.data_seed!=data_seed:
            raise ValueError('Projection changed')
        for k,v in net.state_dict().items():
            if '.decoder.' not in k and not torch.equal(v,ref.state_dict()[k]):
                raise ValueError(f'Changed encoder or gate: {k}')
        row = inspect(net.double(),name,data_seed)
        print(name,seed,arm,*[row[k] for k in ('soft','seam_c1_p95','seam_transition_c1_p95',
                                              'seam_cycle_jac_max','outside','ordered_pairs')],flush=True)
        stats.append(dict(name=name,seed=seed,data_seed=data_seed,arm=arm,**row))
    for key in ('seam_edges','ordered_pairs','ordered_triples','U_overlap_points',
                'U_pl_pass','U_sigma_min','U_pair_opportunities','U_overlap_pairs'):
        if len({r[key] for r in stats})!=1:
            raise AssertionError(key)
    table(dest,stats)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    check(args.tag,args.source,args.name,args.seed)
