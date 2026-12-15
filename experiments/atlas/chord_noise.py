"""Measure sensitivity to noise outside Lorenz's linear observation span at t=.99."""
import argparse

import torch

from chord_base import dataset,global_ck
from chord_train import model
from flow_test import heldout
from origin_fit import digest
from pilot import OUT,smooth
from core.model import BottleneckNet
from report import table


@torch.no_grad()
def evaluate(early,net,x,projection,eps,radius):
    # This is the full 3D linear span, not a local tangent estimate. The same
    # noise realizes both inputs, so their difference is exactly complementary.
    q = torch.linalg.qr(projection).Q
    inputs = [.99*x,.99*x+.01*((eps@q)@q.T),.99*x+.01*eps]

    def predict(points):
        blocks = []
        for a in points.split(512):
            t = a.new_full((len(a),1),.99)
            h = early.encode(a,t)
            torch.testing.assert_close(h,net.autoencoder.encode(a,t),rtol=0,atol=0)
            gate = net.moe.gate(h).softmax(1)
            hard,_ = net.moe(h,hard=True,decode=net.autoencoder.decode)
            blocks.append((h,early.decode(h),hard,gate))
        return [torch.cat(part) for part in zip(*blocks)]

    h,phase1,hard,g = zip(*(predict(a) for a in inputs))
    row = {}
    for key,i,j in [('span',0,1),('complement',1,2),('full',0,2)]:
        row[key+'_flips'] = int((g[i].argmax(1)!=g[j].argmax(1)).sum())
        row[key+'_tv'] = float(.5*(g[i]-g[j]).abs().sum(1).mean())
        denom = (inputs[i]-inputs[j]).norm()
        for name,y in [('h',h),('phase1',phase1),('hard',hard)]:
            row[f'{name}_{key}_gain'] = float((y[i]-y[j]).norm()/denom)
    for name in ('h','phase1','hard'):
        row[name+'_ratio'] = row[name+'_complement_gain']/row[name+'_span_gain']
    for name,y in [('phase1',phase1),('hard',hard)]:
        for key,a in zip(('clean','span','full'),y):
            row[f'{name}_{key}'] = float((a-x).square().sum(1).mean().sqrt()/radius)
    return row


def run(tag,root,data_seed,seed,mode):
    dest = OUT/tag/f'{data_seed}_{seed}_{mode}_noise.csv'
    if dest.exists():
        raise FileExistsError(dest)
    ds = dataset(data_seed)
    key = (root,data_seed,seed,mode)
    ck = global_ck(*key)
    if ck['meta']['observations']!=digest(ds.high):
        raise ValueError('Mismatched training observations')
    early = smooth(BottleneckNet(64),18.)
    early.load_state_dict(ck['model'])
    early.double().eval()
    radius = float((ds.high-ds.high.mean(0)).square().sum(1).mean().sqrt())
    test_seed,draw = 451174,451176
    x = heldout(ds,test_seed).flatten(0,1).double()
    projection = torch.from_numpy(ds.projection_matrix).double()
    eps = torch.randn(x.shape,generator=torch.Generator().manual_seed(draw),dtype=x.dtype)
    rows = []
    for arm in ('difference','residual'):
        net = model(*key,arm).double().eval()
        info = evaluate(early,net,x,projection,eps,radius)
        rows.append(dict(name='lorenz',data_seed=data_seed,seed=seed,mode=mode,arm=arm,
                         k=net.moe.n_experts,n=len(x),test_seed=test_seed,draw=draw,
                         initial=digest(eps),radius=radius,**info))
    dest.parent.mkdir(exist_ok=True,parents=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('diffusion','clean'),required=True)
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
