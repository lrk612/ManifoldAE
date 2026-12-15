"""Same clean samples and optimizer budget, with and without diffusion pretraining."""
import argparse
import hashlib

import torch

from pilot import OUT, SHAPES, prepare, save_state, smooth
from core.model import BottleneckNet
from optimization import optimize


def digest(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def batch_loss(net, x, t, noise, mode):
    if mode == 'clean':
        # The atlas consumes the noise-free endpoint at .99 for both arms.
        return (net(.99*x, torch.full_like(t,.99))-x).square().mean()
    if mode == 'diffusion':
        xt = t*x+(1-t)*noise
        v = (net(xt,t)-xt)/(1-t)
        return (v-(x-noise)).square().mean()
    raise ValueError(mode)


def fit(name, cfg, *, observations=None):
    if observations is None:
        _,data,_,_,_ = prepare(name,cfg.data_seed)
    else:
        data = observations
    x = data.to(cfg.device).contiguous()
    folder = OUT/cfg.tag/cfg.mode/f's{cfg.seed}'
    dest = folder/f'{name}.pth'
    if dest.exists():
        raise FileExistsError(dest)
    folder.mkdir(exist_ok=True,parents=True)
    torch.manual_seed(cfg.seed)
    net = smooth(BottleneckNet(64),18.).to(x.device)
    lr = .001
    opt = torch.optim.Adam(net.parameters(),lr=x.new_tensor(lr),fused=x.is_cuda,capturable=x.is_cuda)
    initial = digest(torch.nn.utils.parameters_to_vector(net.parameters()))
    # Identical RNG consumption even when the clean arm does not use the draws.
    def step():
        opt.zero_grad(set_to_none=True)
        i = torch.randint(len(x),(cfg.batch,),device=x.device)
        t = torch.rand((cfg.batch,1),device=x.device).clamp(.01,.99)
        noise = torch.randn((cfg.batch,x.shape[1]),device=x.device)
        loss = batch_loss(net,x[i],t,noise,cfg.mode)
        loss.backward()
        opt.step()
        return torch.stack([loss.detach(),i.float().mean()])

    optimize(step,opt,[lr],cfg.steps,name,every=10000)
    state = torch.cuda.get_rng_state(x.device) if x.is_cuda else torch.get_rng_state()
    meta = dict(name=name,seed=cfg.seed,data_seed=cfg.data_seed,mode=cfg.mode,batch=cfg.batch,
                steps=cfg.steps,observations=digest(x),initial=initial,rng=digest(state))
    print(meta,flush=True)
    save_state(dest,{'model':net.state_dict(),'meta':meta})


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('mode',choices=('clean','diffusion'))
    p.add_argument('names',nargs='+',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=100000)
    p.add_argument('--batch',type=int,default=256)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    for system in args.names:
        fit(system,args)
