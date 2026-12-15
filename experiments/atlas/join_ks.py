"""Run the same low-dimensional chart learner on native 64-point KS fields."""
import argparse
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import torch

from ability_fit import train_gate
from holdout import neighborhood
from join_train import fit
from origin_fit import digest, fit as pretrain
from origin_switch import SplitDenoiser
from pilot import OUT, MoE_BottleneckNet, smooth, save_state
from core.model import BottleneckNet
from pde.run import eigen_axes, SYSTEMS
from report import table
import data.pde as pde
import learn
import noise

D = SYSTEMS['ks'][0]


def dataset(data):
    old = pde.RAW
    try:
        pde.RAW = Path(data)/'data/raw'
        return pde.load_data('ks')
    finally:
        pde.RAW = old


def read(path,device='cpu'):
    return torch.load(path,map_location=device,weights_only=True)


def inputs(data):
    raw = dataset(data)['diffusion_train']
    center = raw.mean(0)
    scale = (raw-center).square().mean().sqrt().clamp_min(1.e-8)
    return (raw-center)/scale,center,scale


def arms(mode):
    if mode not in ('diffusion','clean'):
        raise ValueError(mode)
    return ('original','start','dual','secant','joint')+(('anchored',) if mode=='diffusion' else ())


def chart(ck,device):
    net = MoE_BottleneckNet(64,intrinsic_dim=D,n_experts=4*D)
    net.load_state_dict(ck['model'])
    smooth(net.autoencoder,ck['args']['beta'])
    smooth(net.moe,ck['args']['local_beta'])
    return net.to(device).eval().requires_grad_(False)


def train(tag,data,seed,mode,device):
    x,center,scale = inputs(data)
    folder = OUT/tag/mode/f's{seed}'
    if folder.exists():
        raise FileExistsError(folder)
    torch.manual_seed(1)
    split,_ = eigen_axes(x)
    cfg = SimpleNamespace(tag=tag,mode=mode,seed=seed,data_seed=1,device=device,batch=256,steps=100000)
    pretrain('ks',cfg,observations=x)
    state = read(folder/'ks.pth')
    if state['meta']['observations']!=digest(x):
        raise ValueError('Different training fields')
    nn = neighborhood(x.numpy(),D)[0]
    args = learn.arguments([str(folder.relative_to(OUT)/'original'),'ks','--endpoint-only','--device',device,
                            '--factor','4','--seed',str(seed),'--align','.5','--nn',str(nn)],systems=('ks',))
    args.pair_nn = 40
    learn.train('ks',args,initial=state['model'],observations=(x,split,D))
    raw = read(folder/'original/ks.pth')
    net = chart(raw,device)
    train_x = x.to(device).contiguous()
    adapter = None
    clock = None
    if mode=='diffusion':
        # Fit the correction before the gate update, as in the other systems.
        clock = noise.local_time(net,train_x,split)
        torch.manual_seed(seed)
        adapter = noise.NoiseEncoder(64).to(device)
        noise.fit(net,adapter,train_x,clock,SimpleNamespace(batch=256,steps=5000,sample_target=False))
        save_state(folder/'calibrated.pth',dict(adapter=adapter.state_dict(),clock=clock))
    gate = train_gate(net,train_x,seed,'set',.05)
    if gate['observations']!=state['meta']['observations']:
        raise ValueError('Changed training data')
    table(folder/'gate.csv',[dict(seed=seed,mode=mode,nn=nn,split=split,clock=clock,
                                   initial=state['meta']['initial'],rng=state['meta']['rng'],**gate)])
    save_state(folder/'start.pth',dict(model=net.state_dict(),args=raw['args'],center=center,scale=scale))
    records = []
    for arm in arms(mode)[2:]:
        model = deepcopy(net)
        info = fit(model,train_x,seed,arm,adapter,clock)
        if info['gate']!=gate['new']:
            raise ValueError('Wrong source gate')
        save_state(folder/f'{arm}.pth',dict(model=model.state_dict(),args=raw['args']))
        records.append(dict(mode=mode,seed=seed,arm=arm,**info))
    table(folder/'training.csv',records)


def difference(tag,source,data,seed,mode,device):
    folder = OUT/tag/mode/f's{seed}'
    if folder.exists():
        raise FileExistsError(folder)
    folder.mkdir(parents=True)
    net = chart(read(OUT/source/mode/f's{seed}'/'start.pth'),device)
    x = inputs(data)[0].to(device).contiguous()
    info = fit(net,x,seed,'difference')
    save_state(folder/'difference.pth',dict(model=net.state_dict()))
    table(folder/'difference.csv',[dict(mode=mode,seed=seed,arm='difference',**info)])
    if mode=='diffusion':
        clock = read(OUT/source/mode/f's{seed}'/'calibrated.pth')['clock']
        torch.manual_seed(seed)
        adapter = noise.NoiseEncoder(64).to(device)
        noise.fit(net,adapter,x,clock,SimpleNamespace(batch=256,steps=5000,sample_target=False))
        save_state(folder/'calibrated.pth',dict(adapter=adapter.state_dict(),clock=clock))


def models(source,data,seed,mode,device,extra=None):
    x,center,scale = inputs(data)
    if mode=='v7':
        if seed!=1:
            raise ValueError('Expected the seed 1 checkpoint')
        parent = Path(data)/'log/ks/x64_z64/seed1'
        stats = read(parent/'normalization.pth')
        torch.testing.assert_close(center,stats['center'],atol=1.e-6,rtol=1.e-6)
        torch.testing.assert_close(scale,stats['scale'],atol=1.e-6,rtol=1.e-6)
        center,scale = stats['center'],stats['scale']
        torch.manual_seed(1)
        clock,_ = eigen_axes((dataset(data)['diffusion_train'].to(device)-center.to(device))/scale.to(device))
        model = MoE_BottleneckNet(64,intrinsic_dim=D,n_experts=2*D)
        model.load_state_dict(read(parent/'K4D2/MoE/model.pth'))
        torch.testing.assert_close(model.autoencoder.state_dict(),read(parent/'model.pth'),rtol=0,atol=0)
        model = model.to(device).eval().requires_grad_(False)
        yield 'v7',model,model,clock,center,scale
        return
    folder = OUT/source/mode/f's{seed}'
    start = read(folder/'start.pth')
    early = read(folder/'ks.pth')
    if early['meta']['observations']!=digest(x) or not torch.equal(start['center'],center) or not torch.equal(start['scale'],scale):
        raise ValueError('KS data do not match training')
    if mode=='diffusion':
        adapter = read(folder/'calibrated.pth')
        base = smooth(BottleneckNet(64),18.)
        base.load_state_dict(early['model'])
        base = base.to(device).eval().requires_grad_(False)
    if extra:
        requested = ['start','difference']
        if mode=='diffusion':
            requested.append('calibrated')
    else:
        requested = arms(mode)
    for arm in requested:
        if arm in ('difference','calibrated'):
            new = OUT/extra/mode/f's{seed}'
            ck = dict(**read(new/'difference.pth'),args=start['args'])
            if arm=='calibrated':
                calibrated = read(new/'calibrated.pth')
                if calibrated['clock']!=adapter['clock']:
                    raise ValueError('Different sampling clock')
                adapter = calibrated
        else:
            ck = read(folder/('original/ks.pth' if arm=='original' else f'{arm}.pth'))
        for key,v in start['model'].items():
            if key.startswith(('moe.experts.','autoencoder.decoder.')) and arm!='original':
                continue
            if key.startswith('moe.gate.') and arm=='original':
                continue
            if not torch.equal(v,ck['model'][key]):
                raise ValueError(key)
        net = chart(ck,device)
        gen,clock = None,None
        if mode=='diffusion':
            clock = adapter['clock']
            late = noise.attach(deepcopy(net),adapter['adapter'],device)
            late.switch_time = clock
            gen = SplitDenoiser(base,late).eval().requires_grad_(False)
        yield arm,net,gen,clock,center,scale


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--data',type=Path,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),required=True)
    p.add_argument('--seed',required=True,type=int)
    p.add_argument('--device',default='cuda')
    p.add_argument('--difference-from',metavar='SOURCE')
    torch.set_num_threads(1)
    args = vars(p.parse_args())
    source = args.pop('difference_from')
    if source:
        difference(source=source,**args)
    else:
        train(**args)
