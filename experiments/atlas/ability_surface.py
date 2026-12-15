"""Remeasure chart validity and transitions after changing the gate only."""
import argparse
import copy
import math

import torch

from ability_fit import ARMS, checkpoint
from cross_check import inspect
from cross_derivative import feature, ordered
from cross_domain import checks
from origin_geometry import geometry
from pilot import HERE, OUT, SHAPES, load
from report import rows, table
import topology
import transition
import verify


def gates(name,seed):
    # Resolve the train-only graph rule just once, including projection 31.
    source = checkpoint(name,seed)
    base = load(name,source).requires_grad_(False)
    if base.data_seed!=(31 if seed==29 else 1):
        raise ValueError('Unexpected observation projection')
    yield 'original','start',True,base
    reference = base.moe.gate.state_dict()
    shared = None
    for root,tol in [('abilityFit',.05),('abilityStrict',.01)]:
        records = rows(OUT/root/f'{name}_{seed}_train.csv')
        if tuple(r['arm'] for r in records)!=ARMS:
            raise ValueError('Incomplete gate controls')
        for record in records:
            arm = record['arm']
            path = OUT/root/arm/f's{seed}'/f'{name}.pth'
            ck = torch.load(path,map_location='cpu',weights_only=True)
            expected = dict(name=name,seed=seed,source=source,data_seed=base.data_seed,
                            tolerance=tol,arm=arm)
            if any(ck[k]!=v for k,v in expected.items()) or any(
                str(ck[k])!=v for k,v in record.items()):
                raise ValueError(f'Unpaired gate: {path}')
            key = ck['observations'],ck['old']
            if shared is not None and shared!=key:
                raise ValueError('Different training points or initial scores')
            shared = key
            net = copy.deepcopy(base)
            net.moe.gate.load_state_dict(ck['gate'],strict=True)
            for k,v in net.moe.gate.state_dict().items():
                if not torch.equal(v,ck['gate'][k]) or not torch.isfinite(v).all():
                    raise ValueError(f'Invalid gate weights: {path}, {k}')
            same = all(torch.equal(v,ck['gate'][k]) for k,v in reference.items())
            if not ck['steps'] and (not same or ck['old']!=ck['new']):
                raise ValueError(f'Inactive gate changed: {path}')
            yield root,arm,same,net


@torch.no_grad()
def measure(net,name,data_seed):
    net = copy.deepcopy(net).double()
    pr = topology.ManifoldDataset(name,high_dim=64,seed=data_seed).projection_matrix
    obs = torch.from_numpy(pr.T).double()
    domains = []
    for grid in (96,192):
        mesh = topology._mesh(name,grid**2 if name=='circle' else grid)
        x = torch.from_numpy(mesh[0]@pr.T)
        logits = torch.cat([net.moe.gate(feature(net,t)) for t in x.split(1024)])
        if ((logits.amax(1,keepdim=True)-logits)==.5).any():
            raise ValueError('Threshold tie')
        pairs = ordered(logits)
        # Boundaries and pairs depend on the new gate. Never reuse the old indices.
        radius,q,a,b,third,width = transition._boundaries(net,name,obs,grid)
        sites = transition._native(name,q)@obs
        ids = torch.arange(len(q)).repeat(2)
        switches = torch.stack((ids,torch.cat((a,b)),torch.cat((b,a))),1) if len(q) else []
        for region,points,directions in [('band',x,pairs),('tie',sites,switches)]:
            row = checks(net,points,directions,radius) if len(directions) else dict(checks=0)
            domains.append(dict(grid=grid,region=region,third=third,width=width,**row))
        if grid==96:
            if len(pairs):
                stats = inspect(net,name,data_seed)
                if stats['outside']!=domains[0]['outside'] or stats['ordered_pairs']!=len(pairs):
                    raise ValueError('Inconsistent overlap checks')
            else:
                # Missing overlaps leave transition scores undefined, not perfect.
                stats = geometry(net,name,data_seed)
                stats.update(verify.evaluate(net,x),ordered_pairs=0,ordered_triples=0)
            if stats['seam_edges']!=len(q):
                raise ValueError('Inconsistent seam count')
    return stats,domains


def verify_start(name,seed,stats,domains):
    def reference(kind):
        return [r for r in rows(HERE/'results'/f'cross_{kind}.csv')
                if r['name']==name and int(r['seed'])==seed and r['arm']=='start']
    original, = reference('geometry')
    for k in ('soft','hard','seam_c1_p95','seam_transition_c1_p95','seam_cycle_jac_max',
              'seam_edges','ordered_pairs','U_pl_pass','U_overlap_pairs','U_sigma_min'):
        if not math.isclose(stats[k],float(original[k]),rel_tol=1.e-8,abs_tol=1.e-10):
            raise ValueError(f'Baseline mismatch: {name} {seed} {k}')
    for row in domains:
        ref, = [r for r in reference('domain') if int(r['grid'])==row['grid']
                and r['region']==row['region']]
        if any(row[k]!=int(ref[k]) for k in ('checks','outside','direct_bad','across_bad')):
            raise ValueError('Baseline domain mismatch')


def run(tag,name,seed):
    dest = OUT/tag
    dest.mkdir(parents=True,exist_ok=True)
    paths = [dest/f'{name}_{seed}_{key}.csv' for key in ('geometry','domain')]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    geometry_rows,domain_rows = [],[]
    for root,arm,same,net in gates(name,seed):
        reused = same and arm!='start'
        if reused:
            stats,domains = baseline
        else:
            stats,domains = measure(net,name,net.data_seed)
            if arm=='start':
                verify_start(name,seed,stats,domains)
                baseline = stats,domains
        key = dict(name=name,seed=seed,data_seed=net.data_seed,root=root,arm=arm,
                   identical=int(same),reused=int(reused))
        geometry_rows.append(dict(**key,**stats))
        domain_rows.extend(dict(**key,**r) for r in domains)
        print(name,seed,root,arm,stats['soft'],stats['U_pl_pass'],stats['seam_edges'],flush=True)
    table(paths[0],geometry_rows)
    table(paths[1],domain_rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--tag',required=True)
    p.add_argument('--name',required=True,choices=SHAPES)
    p.add_argument('--seed',required=True,type=int)
    args = p.parse_args()
    torch.set_num_threads(1)
    run(args.tag,args.name,args.seed)
