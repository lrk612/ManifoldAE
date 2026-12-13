"""Compare mean and upper-tail risks on the same fixed chart domains."""
import argparse
import copy
import torch

from pilot import OUT, SYSTEMS, load, prepare, neighbors, save_state
from admission import audit
from verify import encode
from learn import experts
from optimization import optimize
from report import table


def fit(net,x,ts,cfg):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    base,moe = net.autoencoder,net.moe
    teacher = copy.deepcopy(net)
    h = encode(net,x)
    logits = moe.gate(h)
    support = logits.amax(1,keepdim=True)-logits < .5
    # Every candidate, including a nonwinning expert at a seam, is an anchor.
    point,chart = torch.where(support)
    near = neighbors(x,min(40,len(x)-1))[point]
    valid = support[near,chart[:,None]]
    scale = (x-x.mean(0)).square().sum(1).mean()
    size = cfg.batch
    row = torch.arange(size,device=x.device)
    count = (size+19)//20
    rates = [.00025,.00005]
    groups = [dict(params=m.requires_grad_(True).parameters(),lr=x.new_tensor(lr))
              for m,lr in zip((moe.experts,base.decoder),rates)]
    opt = torch.optim.Adam(groups,fused=True,capturable=x.is_cuda)

    def step():
        opt.zero_grad(set_to_none=True)
        idx = torch.randint(len(point),(size,),device=x.device)
        i,k = point[idx],chart[idx]
        choose = torch.rand((size,near.shape[1]),device=x.device)
        col = choose.masked_fill(~valid[idx],-1).argmax(1)
        # Isolated candidates still contribute the point loss, with zero secant.
        j = torch.where(valid[idx,col],near[idx,col],i)
        u = torch.randint(len(x),(size,),device=x.device)
        t = .01+.98*torch.rand((size,1),device=x.device)
        noisy = base.encode(t*x[u]+(1-t)*torch.randn_like(x[u]),t)
        f,_ = experts(moe,torch.cat([h[i],h[j],noisy]))
        a,b,late = f.chunk(3)
        # A categorical draw estimates gate-weighted per-expert distillation.
        cdf = moe.gate(noisy).softmax(1).cumsum(1)
        expert = (cdf<torch.rand_like(t)).sum(1).clamp_max(moe.n_experts-1)
        old,_ = experts(teacher.moe,noisy)
        target = teacher.autoencoder.decode(torch.where(t<ts,noisy,old[row,expert]))
        routed = torch.where(t<ts,noisy,late[row,expert])
        y,z,pred = base.decode(torch.cat([a[row,k],b[row,k],routed])).chunk(3)
        r,s = y-x[i],z-x[j]
        dist = (x[i]-x[j]).square().sum(1).clamp_min(1.e-12*scale)
        # At the admission thresholds (0.05 and 1) the two risks are equal.
        error = r.square().sum(1)/scale
        secant = .05**2*(r-s).square().sum(1)/dist
        mean = error.mean()+secant.mean()
        tail = error.topk(count).values.mean()+secant.topk(count).values.mean()
        denoise = (pred-target).square().sum(1).mean()/scale
        loss = mean+cfg.strength*tail+.1*denoise
        loss.backward()
        opt.step()
        return torch.stack([mean,tail,denoise]).detach()

    optimize(step,opt,rates,cfg.steps,'risk',every=500,floor=.01)


def train(cfg):
    name = cfg.name
    folder = OUT/cfg.tag
    folder.mkdir(exist_ok=True,parents=True)
    dest,log = folder/f'{name}.pth',folder/f'audit_{name}.csv'
    if dest.exists() or log.exists():
        raise FileExistsError(f'Use a fresh tag for {name}.')
    ck = torch.load(OUT/cfg.source/f'{name}.pth',map_location='cpu',weights_only=True)
    if 'model' not in ck:
        raise ValueError('Supply a chart checkpoint before noise calibration.')
    seed = ck.get('data_seed',1)
    net = load(name,cfg.source,cfg.device)
    _,x,_,ts,_ = prepare(name,seed)
    fit(net,x.to(cfg.device),ts,cfg)
    ck.update(model=net.state_dict(),data_seed=seed,risk=vars(cfg))
    save_state(dest,ck)
    checks = audit(net.cpu().double(),x.double(),SYSTEMS[name][0])
    table(log,[dict(name=name,tag=cfg.tag,source=cfg.source,data_seed=seed,
                    strength=cfg.strength,**r) for r in checks])
    print(name,'admitted',sum(r['accepted'] for r in checks),len(checks),flush=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('name',choices=SYSTEMS)
    p.add_argument('--strength',type=int,choices=(0,1),default=1)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=120)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(p.parse_args())
