"""Teach the encoder to keep only changes passed by the frozen reconstruction."""
import argparse
import copy

import torch

from origin_fit import BottleneckNet, digest
from origin_charts import read
from optimization import optimize
from pilot import OUT, SHAPES, prepare, save_state, smooth


def codes(net,x):
    return net.encode(.99*x,x.new_full((len(x),1),.99))


@torch.no_grad()
def response(teacher,points):
    # Used only as a training target. No projection or second pass at inference.
    return codes(teacher,teacher.decode(codes(teacher,points)))


def train(cfg):
    name = cfg.name
    ck = read(cfg.source,name,cfg.mode,cfg.seed,cfg.data_seed)
    folder = OUT/cfg.tag/cfg.mode/f's{cfg.seed}'
    dest = folder/f'{name}.pth'
    if dest.exists():
        raise FileExistsError(dest)
    folder.mkdir(exist_ok=True,parents=True)
    x = prepare(name,cfg.data_seed)[1].to(cfg.device).contiguous()
    if digest(x)!=ck['meta']['observations']:
        raise ValueError('Distillation data differ from Phase 1')
    teacher = smooth(BottleneckNet(64),18.).to(x.device).eval().requires_grad_(False)
    teacher.load_state_dict(ck['model'])
    student = copy.deepcopy(teacher)
    student.encoder.requires_grad_(True)
    h = codes(teacher,x)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    scale = (h-h.mean(0)).square().sum(1).mean()
    lr = .0005
    opt = torch.optim.Adam(student.encoder.parameters(),lr=x.new_tensor(lr),
                           fused=x.is_cuda,capturable=x.is_cuda)
    torch.manual_seed(cfg.seed+10000)

    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(cfg.batch,),device=x.device)
        samples = x[i]
        noise = cfg.sigma*radius*torch.randn_like(samples)
        endpoints = torch.cat([samples+noise,samples-noise])
        target = response(teacher,endpoints)
        goal = target[:cfg.batch]-target[cfg.batch:]
        anchor,plus,minus = codes(student,torch.cat([samples,endpoints])).chunk(3)
        clean = (anchor-h[i]).square().sum(1).mean()/scale
        directional = ((plus-minus-goal)/(2*cfg.sigma)).square().sum(1).mean()/scale
        loss = clean+cfg.weight*directional
        loss.backward()
        opt.step()
        return torch.stack([clean,directional]).detach()

    optimize(step,opt,[lr],cfg.steps,name)
    state = torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.get_rng_state()
    meta = dict(**ck['meta'],direction_steps=cfg.steps,sigma=cfg.sigma,weight=cfg.weight,
                direction_batch=cfg.batch,direction_rng=digest(state))
    save_state(dest,dict(model=student.state_dict(),meta=meta))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('mode',choices=('clean','diffusion'))
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=6000)
    p.add_argument('--batch',type=int,default=192)
    p.add_argument('--weight',type=float,default=.1)
    p.add_argument('--sigma',type=float,default=.01)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    if args.sigma<=0 or args.weight<0:
        p.error('Expected positive sigma and nonnegative weight.')
    torch.set_num_threads(1)
    train(args)
