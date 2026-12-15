"""Match short Euler trajectories to a common frozen model. Only local inverses train."""
import torch

from pilot import OUT
from core.phase2 import sampling_prediction
from corridor_eval import restore
from fiber_fit import get,run,settings
from learn import experts
from report import table


def advance(x,pred,t,dt,field):
    return x+((pred-x)*(dt/(1.-t)) if field else (pred-x)/(1.-t)*dt)


@torch.no_grad()
def path(model,noise,ts,field):
    """Store both modes after the global denoiser, indexed by step, mode and particle."""
    times = torch.linspace(.01,.99,100,device=noise.device)
    dt = times[1]-times[0]
    active = torch.tensor([v>=ts for v in times.tolist()],device=noise.device)
    paths = []
    for hard in (False,True):
        x = noise.clone()
        tape = []
        for v in times:
            t = v.expand(len(x),1)
            pred,gate = sampling_prediction(model,x,t,ts,hard)
            if gate is not None:
                tape.append(x)
            x = advance(x,pred,t,dt,field)
        paths.append(torch.stack([*tape,x]))
    if len(tape)<4 or len(tape)!=int(active.sum()):
        raise ValueError('Require at least four MoE updates.')
    return times[active],dt,torch.stack(paths,1)


def predict(net,x,t,hard):
    """Batched Soft and Hard. Recompute the gate at every student state."""
    h = net.autoencoder.encode(x,t)
    f,_ = experts(net.moe,h)
    g = net.moe.gate(h).softmax(1)
    idx = g.argmax(1,keepdim=True)
    p = torch.where(hard[:,None],torch.zeros_like(g).scatter(1,idx,1.),g)
    y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,g.shape)
    return (p[:,:,None]*y).sum(1)


def rollout(net,bank,rows,steps,field):
    """Paired end indices so one-step and four-step losses touch the same noise levels."""
    if steps not in (1,4):
        raise ValueError('Expected a one- or four-step comparison.')
    times,dt,states = bank
    n = states.size(2)
    mode,particle = rows.div(n,rounding_mode='floor')%2,rows%n
    end = 4+rows.div(2*n,rounding_mode='floor')
    x = states[end-steps,mode,particle]
    keep = 1.
    for j in range(steps,0,-1):
        t = times[end-j,None]
        x = advance(x,predict(net,x,t,mode.bool()),t,dt,field)
        keep = keep*(1.-dt/(1.-t))
    # Constant perturbations of the denoised point contribute 1-keep after the window.
    return (x-states[end,mode,particle])/(1.-keep)


class Match:
    @torch.no_grad()
    def __init__(self,cfg,base,x,unit,ts):
        teacher = get(cfg,base,'refine').eval().requires_grad_(False)
        self.unit,self.ts,self.field = unit,ts,cfg.name=='ks'
        def noise(seed,n):
            g = torch.Generator(device=x.device).manual_seed(seed)
            return torch.randn((n,x.size(1)),device=x.device,generator=g)
        self.bank = path(teacher,noise(40231,512),ts,self.field)
        self.noise = noise(40232,256)
        self.probe = path(teacher,self.noise,ts,self.field)[2]
        self.dest = OUT/cfg.tag/'drift.csv'
        self.rows = []
        high = 2*512*(len(self.bank[0])-3)
        self.tape = torch.randint(high,(cfg.steps+8,cfg.batch),
                                  generator=torch.Generator().manual_seed(cfg.seed+9431)).to(x.device)
        for key in cfg.parents:
            self.measure(key,get(cfg,base,key))
            for arm in ('plain','guard'):
                self.measure(key+'_'+arm,restore(cfg,base,key+'_'+arm))

    def wrap(self,net,arm,extra):
        steps = 1 if arm=='one' else 4
        def update(h,y,target,j):
            idx = self.tape.index_select(0,extra.step)[0]
            dist = rollout(net,self.bank,idx,steps,self.field)
            return extra(h,y,target,j)+4.*self.unit**2*dist.square().sum(1).mean()
        return update

    @torch.no_grad()
    def measure(self,key,net):
        _,_,states = path(net,self.noise,self.ts,self.field)
        err = (states-self.probe).norm(dim=3)*self.unit
        for hard in (0,1):
            a = err[:,hard]
            self.rows.append(dict(tag=key,hard=hard,steps=len(a)-1,n=a.size(1),
                                  start=float(a[0].amax()),rms=float(a[1:].square().mean().sqrt()),
                                  last=float(a[-1].mean()),p95=float(a[-1].quantile(.95))))
        table(self.dest,self.rows)


if __name__=='__main__':
    # The plain and guarded controls used for held diagnostics are never training targets.
    run(settings(('one','four','both'),comparison=True),Match)
