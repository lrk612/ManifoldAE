"""Recheck each chart and both transition directions with a fixed neural gate."""
import argparse
import copy
import math

import torch

from ability_surface import measure
from cross_derivative import feature
from origin_fit import digest
from pilot import HERE, OUT, SHAPES
from report import rows, table
import topology
import transition


def reference(kind,name,seed):
    return [r for r in rows(HERE/'results'/f'ability_{kind}.csv')
            if r['name']==name and int(r['seed'])==seed
            and r['root']=='abilityFit' and r['arm']=='set']


@torch.no_grad()
def partition(net,name):
    # Count agreement alone can hide a moved seam. Match every candidate set,
    # winner, ordered switch pair and bisection location on both grids.
    net = copy.deepcopy(net).cpu().double().eval()
    obs = torch.from_numpy(topology.ManifoldDataset(
        name,high_dim=64,seed=net.data_seed).projection_matrix.T).double()
    signature = []
    for n in (96,192):
        mesh = topology._mesh(name,n*n if name=='circle' else n)
        x = torch.from_numpy(mesh[0])@obs
        score = torch.cat([net.moe.gate(feature(net,t)) for t in x.split(1024)])
        mask = score>=score.amax(1,keepdim=True)-.5
        _,q,a,b,third,_ = transition._boundaries(net,name,obs,n)
        signature.append((digest(score.argmax(1)),digest(mask),digest(q),third,
                          digest(a) if len(q) else None,digest(b) if len(q) else None))
    return signature


def paired(stats,domains,base,checks,is_start):
    # Geometry of the encoded simplices can change, including collisions,
    # singular values and the results of clipping. Only fix source counts.
    fields = ['grid','allocated','scan_points','mesh_points','U_overlap_points',
              'A_pair_opportunities','U_pair_opportunities','A_active','U_active',
              'seam_edges','seam_third_intervenes','ordered_pairs','ordered_triples',
              'triple_groups','triple_points']
    if is_start:
        fields += ['soft','hard','seam_c1_p95','seam_transition_c1_p95','seam_cycle_jac_max',
                   'A_pl_pass','U_pl_pass','A_overlap_pairs','U_overlap_pairs','U_sigma_min']
    for k in fields:
        if stats[k] is None and base[k]=='':
            continue
        if not math.isclose(stats[k],float(base[k]),rel_tol=1.e-10,abs_tol=1.e-12):
            raise ValueError(f'Unpaired chart metric: {k}')
    for row in domains:
        ref, = [r for r in checks if int(r['grid'])==row['grid'] and r['region']==row['region']]
        keys = ['checks','third']
        if is_start:
            keys += ['outside','direct_bad','across_bad']
        for k in keys:
            if row[k]!=int(ref[k]):
                raise ValueError(f'Unpaired domain metric: {k}')


def run(tag,source,name,seed,arms):
    from join_train import network
    if not arms or len(set(arms))!=len(arms):
        raise ValueError('Expected distinct arms')
    dest = OUT/tag
    dest.mkdir(parents=True,exist_ok=True)
    paths = [dest/f'{name}_{seed}_{k}.csv' for k in ('geometry','domain')]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    base, = reference('geometry',name,seed)
    checks = reference('domain',name,seed)
    original = network(source,name,seed,'start',device='cpu').eval()
    signature = partition(original,name)
    records,domains = [],[]
    for arm in arms:
        net = original if arm=='start' else network(source,name,seed,arm,device='cpu').eval()
        if net.data_seed!=int(base['data_seed']):
            raise ValueError('Projection changed')
        state = net.state_dict()
        for key,value in original.state_dict().items():
            if key.startswith(('autoencoder.decoder.','moe.experts.')):
                continue
            if not torch.equal(state[key],value):
                raise ValueError(f'Changed shared encoder or gate: {key}')
        if arm!='start' and partition(net,name)!=signature:
            raise ValueError('Different candidate assignments or switch positions')
        stats,batch = measure(net,name,net.data_seed)
        paired(stats,batch,base,checks,arm=='start')
        meta = dict(name=name,seed=seed,data_seed=net.data_seed,arm=arm)
        records.append(dict(**meta,**stats))
        domains.extend(dict(**meta,**r) for r in batch)
        print(name,seed,arm,stats['soft'],stats['U_pl_pass'],stats['seam_c1_p95'],flush=True)
    table(paths[0],records)
    table(paths[1],domains)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--arms',nargs='+',required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(**vars(args))
