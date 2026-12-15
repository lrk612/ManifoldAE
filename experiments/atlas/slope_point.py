"""Verify both matrix multiplication shapes on the same physical contact events."""
import numpy as np
import torch

from echo_gate import fit
from report import rows,table
from slope_fit import OUT,arguments,digest,key,restore,source
from slope_gate import FRESH,probes,replay
from slope_pairs import observations,segment


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    folder = OUT/tag/stem
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    net = restore(args,'firm')
    w,scale,radius = fit(net,ds.high.contiguous().double())
    tracks = observations(ds,FRESH)
    prior = rows(OUT/'slopeJPair'/(stem+'_all')/'contacts.csv')
    reference = rows(OUT/'slopeExample'/stem/'summary.csv')
    fixed = rows(OUT/'slopeGate'/stem/'fixed.csv')
    records = []
    for site,points in probes(tracks,stem):
        def same(v):
            return all(v[k]==str(site[k]) for k in ('expert','first','second'))
        contact, = [r for r in prior if same(r) and r['update']=='firm']
        ref, = [r for r in reference if same(r) and r['update']=='firm']
        # Keep the central physical states exactly fixed while changing the batch size.
        raw = np.stack([segment(451195,int(contact[key0]),True)(float(contact[fraction]))
                        for key0,fraction in [('first','restart_u'),('second','restart_v')]])
        v = torch.from_numpy((raw-tracks.mean)/tracks.sd)
        small = v@tracks.projection
        large = torch.stack([(a.repeat(51,1)@tracks.projection)[25] for a in v])
        if digest(large)!=ref['point'] or digest(small)!=site['point'] or not torch.equal(points,small):
            raise ArithmeticError('Unknown source of point difference')
        diff = float((large-small).abs().max())
        if diff>1.e-12:
            raise ArithmeticError('Changed state')
        previous = {r['policy']:r for r in fixed if same(r)}
        beta, = {float(r['beta']) for r in previous.values()}
        for r in replay(net,large,site['expert'],w,scale,radius,beta):
            old = previous[r['policy']]
            labels = ('left','right','original','different','shared','accurate')
            if old['point']!=site['point'] or any(int(old[k])!=r[k] for k in labels):
                raise ValueError('A routing decision changed')
            delta = max(abs(float(old[k])-r[k]) for k in ('error_a','error_b','risk_a','risk_b'))
            if delta>1.e-12:
                raise ArithmeticError('Mismatch between evaluations')
            records.append(dict(stem=stem,**site,policy=r['policy'],example=ref['point'],
                                point_delta=diff,error_delta=delta,**{k:r[k] for k in labels}))
    table(folder/'summary.csv',records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
