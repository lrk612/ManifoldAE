"""Native-field evaluation with frozen v7, calibrated and metric-corrected gates."""
import argparse
import math
from pathlib import Path
from types import SimpleNamespace

import torch

from pilot import OUT, smooth
import data.pde as pde
from core.model import MoE_BottleneckNet
from core.phase2 import sampling_prediction
from echo_gate import cycle, penalty
from echo_series import readout
from echo_time import temper
from field_noise import FieldCorrection
from noise import Corrected
from origin_fit import digest
from origin_report import DRAWS
from pde.evaluate import SAMPLES, generation_distance, reconstruct, sample
from pde.run import SYSTEMS, SpatialMoEBottleneckNet, eigen_axes
from pde_transfer import encode, even, seams
from report import table


NAMES = ('lo','cylinder','ks','fhn_stable')
DIM = {n:SYSTEMS[n][0] for n in NAMES if n!='fhn_stable'}
DIM['fhn_stable'] = 1


def periodic(root):
    """Always pair the periodic waves with their own normalization and weights."""
    shape = (2,128,128)
    values = pde._read(root/'fhn_periodic.npy',(5632,*shape))
    train = values[:4096]
    return dict(diffusion_train=train,field_shape=shape,test=values[4608:].unsqueeze(0),
                evaluation_scale=train.var(0,unbiased=False).mean().sqrt())


def target_frames(name,sequence):
    # Follow the v7 sampler. FHN draws the truth from the entire test interval.
    return even(sequence if name=='fhn_stable' else even(sequence,1000),SAMPLES)


def load(path):
    return torch.load(path,map_location='cpu',weights_only=True)


def fields(name,archive,device):
    if name not in NAMES:
        raise ValueError(name)
    previous = pde.RAW
    try:
        pde.RAW = archive/'data/raw'
        data = periodic(pde.RAW) if name=='fhn_stable' else pde.load_data(name)
    finally:
        pde.RAW = previous
    raw = data.pop('diffusion_train').to(device)
    root = archive/'log'/name/f'x{raw.size(1)}_z64/seed1'
    stats = load(root/'normalization.pth')
    center,scale = (stats[k].to(device) for k in ('center','scale'))
    if (len(raw)!=4096 or not torch.allclose(center,raw.mean(0),atol=1.e-6)
            or not torch.allclose(scale,(raw-center).square().mean().sqrt(),atol=1.e-6)):
        raise ValueError('Training fields differ from the baseline')
    x = (raw-center)/scale
    del raw
    ref = data['evaluation_scale']
    if name in ('lo','ks'):
        train = even(data['train'].flatten(0,1),2048).to(device)
        ref = (train-train.mean(0)).square().mean().sqrt()
    factor = scale.item()/ref.item()
    if not math.isfinite(factor) or factor<=0 or data['test'].size(0)!=1:
        raise ValueError('Expected one trajectory and a positive evaluation scale')
    sequence = (data['test'][0].to(device)-center)/scale
    return x,sequence,factor,data['field_shape'],root


def checkpoints(name,shape,root,x):
    d = DIM[name]

    def model(count):
        if name=='ks':
            return MoE_BottleneckNet(x.size(1),64,intrinsic_dim=d,n_experts=count)
        return SpatialMoEBottleneckNet(shape,64,d,count)

    torch.manual_seed(1)
    clock,_ = eigen_axes(x)
    base = model(2*d)
    base.load_state_dict(load(root/f'K{2*d}D{d}/MoE/model.pth'))
    phase1 = load(root/'model.pth')
    if any(not torch.equal(v,phase1[k]) for k,v in base.autoencoder.state_dict().items()):
        raise ValueError('Phase 1 and v7 backbones differ')
    folder = OUT/'pde_transfer'
    src = load(folder/'matched'/f'{name}_refined.pth')
    cal = load(folder/'matched_cal'/f'{name}_adapter.pth')
    if src['name']!=name or cal['source']!='matched':
        raise ValueError('Wrong refined chart or adapter source')
    args = src['args']
    net = model(args.get('factor',2)*d)
    net.load_state_dict(src['model'])
    smooth(net.autoencoder,args['beta'])
    smooth(net.moe,args['local_beta'])
    a = cal['adapter']
    adapter = FieldCorrection(a['basis'],a['scale'])
    adapter.load_state_dict(a)
    net.autoencoder = Corrected(net,adapter)
    for m in (base,net):
        m.eval().requires_grad_(False).to(x.device)
    return base,clock,net,float(cal['ts'])


@torch.no_grad()
def fit(net,x,batch=32):
    """Accumulate the normal equations of echo_gate.affine in bounded memory."""
    base = net.autoencoder.backbone
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    if not radius>0:
        raise ValueError('Degenerate training fields')
    gram = rhs = None
    for p in x.split(batch):
        h = encode(base,p)
        dh,y = cycle(base,net.moe.experts,h)
        dx = (y-p[:,None])/radius
        norm = (dx.square().sum(-1,keepdim=True)+.05**2).rsqrt()
        u = (dh*norm).flatten(0,1).double()
        v = (dx*norm).flatten(0,1).double()
        if gram is None:
            gram = u.new_zeros(u.size(1),u.size(1))
            rhs = u.new_zeros(u.size(1),v.size(1))
        gram.addmm_(u.T,u)
        rhs.addmm_(u.T,v)
    ridge = gram.trace()*1.e-6
    if not ridge>0:
        raise ValueError('No feature variation in training cycles')
    gram.diagonal().add_(ridge)
    w = torch.linalg.solve(gram,rhs)
    if not torch.isfinite(w).all():
        raise FloatingPointError('Nonfinite cycle metric')
    return w


class Router(torch.nn.Module):
    def __init__(self,net,w):
        super().__init__()
        self.net = net
        # Keep the small Gram in float64 to limit cancellation near a nullspace.
        self.register_buffer('metric',w@w.T)

    @property
    def autoencoder(self):
        return self.net.autoencoder

    def policy(self,h,t):
        dh,y = cycle(self.autoencoder.backbone,self.net.moe.experts,h)
        dh = dh.double()
        err = ((dh@self.metric)*dh).sum(-1).clamp_min(0.).sqrt().to(h)
        scores = self.net.moe.gate(h)-temper(penalty(err),t)
        return y,scores

    def forward(self,x,t,hard=False):
        h = self.autoencoder.encode(x,t)
        return readout(*self.policy(h,t),hard)

    def endpoint(self):
        """Use the very same gate at .99 in pde_transfer.seams."""
        def gate(h):
            return self.policy(h,h.new_full((len(h),1),.99))[1]
        moe = self.net.moe
        return SimpleNamespace(autoencoder=self.autoencoder,moe=SimpleNamespace(
            gate=gate,n_experts=moe.n_experts,experts=moe.experts))


def verify(model,x,clock,w):
    """Check full W against its Gram and both readouts against decoded experts."""
    net = model.net if w is not None else model
    base = net.autoencoder
    clean = getattr(base,'backbone',base)
    delta = dict(soft_delta=0.,hard_delta=0.)
    for time in (.99,(.99+clock)/2):
        t = x.new_full((len(x),1),time)
        h = base.encode(t*x,t)
        if time==.99:
            torch.testing.assert_close(h,encode(clean,x),rtol=0,atol=0)
        features = torch.stack([expert(h)[0] for expert in net.moe.experts],1)
        s = net.moe.gate(h)
        y = clean.decode(features.flatten(0,1)).unflatten(0,s.shape)
        if w is not None:
            dh = encode(clean,y.flatten(0,1)).unflatten(0,s.shape)-h[:,None]
            s = s-temper(penalty((dh.double()@w).norm(dim=-1).to(s)),t)
        for mode,hard in (('soft',False),('hard',True)):
            actual,g = sampling_prediction(model,t*x,t,clock,hard)
            expected = s.softmax(1)
            if hard:
                ids = s.argmax(1)
                expected = torch.nn.functional.one_hot(ids,s.size(1)).to(s)
                rows = torch.arange(len(x),device=x.device)
                ref = y[rows,ids] if w is not None else clean.decode(features[rows,ids])
            else:
                ref = (y*expected[:,:,None]).sum(1)
            torch.testing.assert_close(g,expected)
            torch.testing.assert_close(actual,ref)
            delta[mode+'_delta'] = max(delta[mode+'_delta'],float((actual-ref).abs().max()))
    return delta


@torch.no_grad()
def run(tag,name,archive,device):
    folder = OUT/tag/name
    paths = [folder/f'{key}.csv' for key in ('scores','samples')]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    x,sequence,factor,shape,root = fields(name,archive,device)
    base,ts,net,clock = checkpoints(name,shape,root,x)
    w = fit(net,x)
    del x
    test = even(sequence,1000)
    truth = target_frames(name,sequence)
    target = digest(truth)
    scores,samples = [],[]
    for arm,model,split,weight in [('v7',base,ts,None),('calibrated',net,clock,None),
                                   ('metric',Router(net,w).eval(),clock,w)]:
        if not 0<=split<.99:
            raise ValueError('Invalid switch time')
        checks = verify(model,test[:32],split,weight)
        endpoint = model.endpoint() if weight is not None else model
        stats = seams(endpoint,sequence,factor)
        meta = dict(name=name,arm=arm,seed=1,ts=split)
        row = dict(**meta,**checks,**stats,k=endpoint.moe.n_experts,d=DIM[name],
                   factor=factor,n_test=len(test),trajectory=digest(sequence))
        for read,hard in (('soft',False),('hard',True)):
            rec = reconstruct(model,test,hard)
            if not torch.isfinite(rec).all():
                raise FloatingPointError((name,arm,read))
            row[read+'_nrmse'] = (rec-test).square().mean().sqrt().item()*factor
            for draw in DRAWS:
                noise = torch.randn((SAMPLES,test.size(1)),generator=torch.Generator().manual_seed(draw))
                generated,_ = sample(model,noise.to(device),split,hard)
                if not torch.isfinite(generated).all():
                    raise FloatingPointError((name,arm,read,draw))
                samples.append(dict(**meta,readout=read,draw=draw,n=SAMPLES,steps=100,
                                    initial=digest(noise),target=target,n_truth=len(truth),
                                    w1=generation_distance(truth,generated)*factor))
        print(row,flush=True)
        scores.append(row)
    folder.mkdir(exist_ok=True,parents=True)
    for path,rows in zip(paths,(scores,samples)):
        table(path,rows)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('name',choices=NAMES)
    cli.add_argument('--archive',type=Path,required=True)
    cli.add_argument('--device',default='cuda')
    args = cli.parse_args()
    torch.set_num_threads(1)
    run(args.tag,args.name,args.archive,args.device)
