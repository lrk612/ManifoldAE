"""Learn compatible inverse maps without moving a single chart boundary."""
import argparse
import torch

from pilot import OUT, SHAPES, load, neighbors, prepare, save_state
from optimization import optimize
from origin_fit import digest
from report import table

ARMS = ('continuation','position','derivative')
EXTRA = ('interior',)


def feature(net, x):
    return net.autoencoder.encode(.99*x,x.new_full((len(x),1),.99))


def ordered(score, margin=.5):
    """All directed overlaps, including every direction at a triple overlap."""
    mask = score >= score.amax(1,keepdim=True)-margin
    different = ~torch.eye(score.size(1),device=score.device,dtype=torch.bool)
    return torch.nonzero(mask[:,:,None] & mask[:,None,:] & different)


def local(layers, ids, x):
    # Each row has one expert and a stencil of points in its coordinates.
    for i in (0,2):
        w = torch.stack([layer[i].weight for layer in layers])[ids]
        b = torch.stack([layer[i].bias for layer in layers])[ids]
        x = torch.baddbmm(b[:,None],x,w.transpose(1,2))
        if i==0:
            x = layers[0][1](x)
    return x


def transfer_loss(net, z, src, dst, delta, scale, interior=False):
    """Differentiate R_j(psi_i(z)) - psi_i(z) in all intrinsic directions."""
    enc = [m.encoder for m in net.moe.experts]
    dec = [m.decoder for m in net.moe.experts]
    stencil = z[:,None]+delta[None]
    y = net.autoencoder.decode(local(dec,src,stencil))
    # Keep gradients w.r.t. decoded inputs even though the encoders are fixed.
    h = feature(net,y.flatten(0,1)).unflatten(0,y.shape[:2])
    across = net.autoencoder.decode(local(dec,dst,local(enc,dst,h)))
    e = across-y
    def energy(a):
        plus,minus = a[:,1:].chunk(2,dim=1)
        return (plus-minus).square().sum((1,2))
    loss = energy(e)/energy(y).detach().clamp_min(1.e-12*scale)
    terms = e[:,0].square().sum(1).mean()/scale,loss.mean()
    if not interior:
        return terms
    # Preserve eligibility for j under the frozen gate. The evaluation
    # threshold is still .5, and the input domains are unchanged.
    score = net.moe.gate(h[:,0])
    gap = score.amax(1)-score.gather(1,dst[:,None]).squeeze(1)
    return (*terms,(gap-.4).relu().square().mean())


def fit(net,x,arm,seed,steps,batch=128):
    if arm not in ARMS+EXTRA:
        raise ValueError(arm)
    net.requires_grad_(False)
    base = net.autoencoder
    enc = [m.encoder for m in net.moe.experts]
    dec = [m.decoder for m in net.moe.experts]
    with torch.no_grad():
        h = feature(net,x)
        z = torch.stack([m(h) for m in enc],1)
        logits = net.moe.gate(h)
        pairs = ordered(logits)
        if not len(pairs):
            raise ValueError('No overlap in training data')
        ids,expert = (logits>=logits.amax(1,keepdim=True)-.5).nonzero().T
        nbr = neighbors(x,40)
        scale = (x-x.mean(0)).square().sum(1).mean()
        d = z.shape[-1]
        eye = torch.eye(d,device=x.device,dtype=x.dtype)*.008
        delta = torch.cat([x.new_zeros(1,d),eye,-eye])
        # Only neighbors in the same domain can anchor a local secant.
        gap = logits.amax(1,keepdim=True)-logits
        valid = gap[nbr[ids],expert[:,None]]<=.5
        a,col = valid.nonzero().T
        left,right,owner = ids[a],nbr[ids[a],col],expert[a]
        if not len(left):
            raise ValueError('No valid anchor pairs')
    torch.manual_seed(seed)
    lr = [.00015,.00004]
    params = [[p for m in dec for p in m.requires_grad_(True).parameters()],
              list(base.decoder.requires_grad_(True).parameters())]
    opt = torch.optim.Adam([dict(params=p,lr=x.new_tensor(r)) for p,r in zip(params,lr)],
                           fused=x.is_cuda,capturable=x.is_cuda)
    def step():
        opt.zero_grad(set_to_none=True)
        k = torch.randint(len(left),(batch,),device=x.device)
        i,j,u = left[k],right[k],owner[k]
        y = base.decode(local(dec,u,torch.stack((z[i,u],z[j,u]),1)))
        residual = y-torch.stack((x[i],x[j]),1)
        clean = residual.square().sum(-1).mean()/scale
        jump = (residual[:,0]-residual[:,1]).square().sum(-1)
        length = (x[i]-x[j]).square().sum(-1).clamp_min(.00001*scale)
        secant = (jump/length).mean()
        row = torch.randint(len(pairs),(batch//2,),device=x.device)
        idx,src,dst = pairs[row].T
        position,derivative,*inside = transfer_loss(net,z[idx,src],src,dst,delta,scale,arm=='interior')
        # Equal forward/backward work, batches and updates for all three arms.
        loss = clean+.01*secant+.2*(arm!='continuation')*position+.0025*(arm in ('derivative','interior'))*derivative
        if inside:
            loss = loss+.01*inside[0]
        loss.backward()
        opt.step()
        return torch.stack((clean,secant,position,derivative)).detach()

    optimize(step,opt,lr,steps,arm,floor=.01)
    with torch.no_grad():
        h1 = feature(net,x)
        if not torch.equal(net.moe.gate(h1),logits) or not torch.equal(torch.stack([m(h1) for m in enc],1),z):
            raise ValueError('Changed partition or coordinates')
    return dict(train_pairs=len(pairs),pair_hash=digest(pairs),coord_hash=digest(z),
                gate_hash=digest(logits),train_edges=len(left),steps=steps,batch=batch)


def source(name,seed,stage,mode):
    # Apply the same train-only graph rule as origin_graph to the new projection.
    if seed==29:
        from holdout import neighborhood
        from pilot import SYSTEMS
        if neighborhood(prepare(name,31)[1].numpy(),SYSTEMS[name][0])[0]!=40:
            return f'originGraphFit/{stage}/transfer/{mode}/s{seed}'
    root = 'originAlign' if mode=='diffusion' else 'originClean'
    return f'{root}/{stage}/transfer/{mode}/s{seed}'


def train(args):
    name,seed = args.name,args.seed
    tag = source(name,seed,args.stage,args.mode)
    ck = torch.load(OUT/tag/f'{name}.pth',map_location='cpu',weights_only=True)
    data_seed = 31 if seed==29 else 1
    if ck['data_seed']!=data_seed or ck['args']['align']!=.5:
        raise ValueError(tag)
    x = prepare(name,data_seed)[1].to(args.device).contiguous()
    rows = []
    for arm in EXTRA if args.interior else ARMS:
        path = OUT/args.tag/arm/f's{seed}'/f'{name}.pth'
        path.parent.mkdir(parents=True,exist_ok=True)
        if path.exists():
            raise FileExistsError(path)
        net = load(name,tag,args.device)
        stats = fit(net,x,arm,seed,args.steps)
        # A structural check also covers unseen inputs.
        for key,value in net.state_dict().items():
            if '.decoder.' not in key and not torch.equal(value.cpu(),ck['model'][key]):
                raise AssertionError(key)
        rows.append(dict(name=name,seed=seed,data_seed=data_seed,source=tag,arm=arm,**stats))
        save_state(path,dict(model=net.state_dict(),args=ck['args'],data_seed=data_seed,cross=rows[-1]))
    table(OUT/args.tag/f'{name}_{seed}_train.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--interior',action='store_true')
    p.add_argument('--mode',choices=('clean','diffusion'),default='diffusion')
    p.add_argument('--stage',choices=('original','distilled'),default='original')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(p.parse_args())
