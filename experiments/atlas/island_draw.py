"""Held-out Lorenz reconstruction and paired generation for the four island arms."""
import argparse

import torch

from chord_base import dataset,global_ck,initial
from chord_draw import calibrated,sample_rows,timed_weights
from chord_soft import accounting,scores
from flow_test import heldout
from origin_fit import digest
from pilot import OUT
from report import table
from verify import encode

ARMS = ('quarter','continue','axis','island')
TEST = 451178


def reconstruction(net,x,radius):
    packets = []
    for batch in x.split(512):
        h = encode(net,batch)
        f,g = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
        packets.append((net.moe.gate(h),y))
    s,y = [torch.cat(u) for u in zip(*packets)]
    # The adapter vanishes at .99, where timed routing equals quadratic weighting.
    torch.testing.assert_close(timed_weights(s,s.new_full((len(x),1),.99)),
                               scores(s,'quadratic').softmax(1),atol=0,rtol=0)
    meta = dict(test_seed=TEST,n=len(x),observations=digest(x),logits=digest(s),k=s.size(1))
    return [dict(**meta,policy=p,**accounting(s,y,x,radius,q))
            for p,q in [('raw','raw'),('timed','quadratic')]]


@torch.no_grad()
def run(tag,data_seed,seed,mode='diffusion',root='islandFit',source='chordFit',
        generate=False,device='cuda'):
    from island_fit import model,triggered
    if generate and mode!='diffusion':
        raise ValueError('Generation requires diffusion checkpoints')
    suffix = 'samples' if generate else mode+'_reconstruction'
    dest = OUT/tag/f'{data_seed}_{seed}_{suffix}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds = dataset(data_seed)
    key = root,data_seed,seed,mode
    split = triggered(*key)
    if generate:
        ck = global_ck(source,data_seed,seed,mode)
        start = initial(source,data_seed,seed,mode,device)
    else:
        device = 'cpu'
        x = heldout(ds,TEST).flatten(0,1).double()
        radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())

    records = []
    for arm in ARMS:
        net = model(*key,arm,device).eval()
        if not generate:
            net.double()
        reuse = not split and arm!='quarter'
        if reuse:
            torch.testing.assert_close(net.state_dict(),quarter,atol=0,rtol=0)
            batch = baseline
        elif generate:
            calibrated_net = calibrated(ds,ck,start,net,data_seed,seed,device,timed=True)
            batch = [dict(r,policy='timed') for r in
                     sample_rows(ds,calibrated_net,data_seed,seed,arm,device,timed=True)]
        else:
            batch = [dict(r,data_seed=data_seed,seed=seed,mode=mode)
                     for r in reconstruction(net,x,radius)]
        if arm=='quarter' and not split:
            quarter,baseline = net.state_dict(),batch
        records.extend(dict(r,arm=arm,triggered=int(split),reuse='quarter' if reuse else '')
                       for r in batch)
    dest.parent.mkdir(parents=True,exist_ok=True)
    table(dest,records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('diffusion','clean'),default='diffusion')
    p.add_argument('--root',default='islandFit')
    p.add_argument('--source',default='chordFit')
    p.add_argument('--generate',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
