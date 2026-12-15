"""Relearn each affected inverse with the same point budget and an observation graph."""
from copy import deepcopy

from scipy.spatial import cKDTree
import torch

from echo_merge import OUT,band,arguments,digest,key,load,save_state,source,starting
from echo_gate import fit
from report import rows,table
from verify import encode


def neighbors(x,count=8):
    """Build observed pairs before chart restriction, ignoring exact repeats."""
    if len(x)<2:
        return None
    d,j = cKDTree(x.numpy()).query(x.numpy(),k=min(count+1,len(x)))
    i = torch.arange(len(x))[:,None].expand_as(torch.as_tensor(j))
    j = torch.as_tensor(j)
    d = torch.as_tensor(d)
    use = (i!=j)&(d>0)
    if not use.any():
        return None
    # The same observation pair has the same weight whichever end selected it.
    edge = torch.unique(torch.sort(torch.stack((i[use],j[use]),1),1).values,dim=0)
    a,b = edge.T
    length = (x[a]-x[b]).norm(dim=1)
    return a,b,length.clamp_min(.1*length.median())


def restrict(graph,mask):
    if graph is None:
        return None
    a,b,length = graph
    kept = mask[a]&mask[b]
    index = mask.long().cumsum(0)-1
    if not kept.any():
        return None
    return index[a[kept]],index[b[kept]],length[kept]


def variation(residual,graph):
    if graph is None:
        return residual.new_zeros(1)
    a,b,length = graph
    return (residual[a]-residual[b]).norm(dim=1)/length


def penalty(residual,graph,limit=None):
    value = variation(residual,graph)
    if limit is not None:
        value = (value-limit).relu()
    return value.square().mean()


def targets(arm,x,y0):
    if arm in ('local','guard'):
        return x
    if arm=='retain':
        return y0
    raise ValueError(arm)


@torch.no_grad()
def repair(net,original,points,k,radius,arm,graph,steps=120,*,gain=.05,derivatives=None):
    # Base representation, original gate, and coordinate heads are fixed.
    shared = net.autoencoder
    expert = net.moe.experts[k]
    decoder = expert.decoder
    h = encode(net,points)
    z = expert.encoder(h)
    y0 = shared.decode(original.moe.experts[k](h)[0])
    reference = targets(arm,points,y0) if derivatives is None else None
    if derivatives is not None:
        from slope_jet import term
        direct = term(*derivatives,original,net,h,z,k)
    # Penalise only added local distortion. Don't anchor a bad derivative to its old value.
    limit = variation(y0-points,graph) if arm=='guard' else None
    decoder.requires_grad_(True)
    opt = torch.optim.LBFGS(decoder.parameters(),lr=1.,max_iter=steps,history_size=24,
                            tolerance_grad=1.e-10,tolerance_change=1.e-14,line_search_fn='strong_wolfe')

    def errors():
        if derivatives is None:
            pred = shared.decode(decoder(z))
            slope = penalty(pred-reference,graph,limit)
        else:
            pred,slope = direct()
        e = (pred-points).norm(dim=1)/radius
        return e.square().mean()+4*(e-.025).relu().square().mean()+gain**2*slope,e,slope

    calls = 0
    def closure():
        nonlocal calls
        calls += 1
        opt.zero_grad(set_to_none=True)
        loss = errors()[0]
        loss.backward()
        return loss
    first,before,d0 = errors()
    with torch.enable_grad():
        opt.step(closure)
    decoder.requires_grad_(False)
    final,after,d1 = errors()
    if not torch.isfinite(final) or final>first+1.e-10:
        raise ArithmeticError('Invalid change in inverse objective')
    return dict(expert=k,points=len(points),edges=len(graph[0]) if graph else 0,steps=steps,calls=calls,
                rms0=float(before.square().mean().sqrt()),rms1=float(after.square().mean().sqrt()),
                worst0=float(before.max()),worst1=float(after.max()),
                slope0=float(d0.sqrt()),slope1=float(d1.sqrt()),loss0=float(first),loss1=float(final))


def folders(args):
    stem = key(*args)
    head = OUT/('spanHead' if args[0]=='klein' else 'spanTransfer')/stem
    anchor = OUT/'spanInverse'/(stem+'_anchor') if args[0]=='klein' else head
    return head,anchor


def restore(args,arm):
    stem = key(*args)
    base = starting(*args)
    if arm=='base':
        return base
    head,anchor = folders(args)
    net = base if arm=='decoder' else load(head,base)
    if arm=='head':
        return net
    tag = 'slopeFit' if arm in ('local','retain','guard') else 'slopeJet'
    folder = {'decoder':OUT/'spanControl'/stem,'anchor':anchor}.get(arm,OUT/tag/(stem+'_'+arm))
    state = torch.load(folder/'inverse.pth',map_location='cpu',weights_only=True)
    update = state.get('update','anchor' if args[0]=='lorenz' and arm=='anchor' else None)
    if (state['stem'],update,state['phase'])!=(stem,arm,args[3]):
        raise ValueError('Different inverse update')
    for k,sd in state['decoders'].items():
        net.moe.experts[k].decoder.load_state_dict(sd)
    return net


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial,arm):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/(stem+'_'+arm)
    head,anchor = folders(args)
    records = rows(head/'training.csv')
    x = source(name,data_seed).high.contiguous()
    if {digest(x)}!={t['observations'] for t in records}:
        raise ValueError('Wrong training set')
    ids = [int(v['expert']) for v in records if int(v['rounds'])]
    control = rows(anchor/('training.csv' if name=='klein' else 'repair.csv'))
    model = starting(*args)
    net = load(head,model).requires_grad_(False)
    obs = x.double()
    radius = (obs-obs.mean(0)).square().sum(1).mean().sqrt()
    mask = torch.cat([band(net.moe.gate(encode(net,b))) for b in obs.split(1024)])
    if [(k,int(mask[:,k].sum())) for k in ids]!=[(int(t['expert']),int(t['points'])) for t in control]:
        raise ValueError('Support differs from the point control')
    original = deepcopy(net.state_dict())
    dest.mkdir(exist_ok=False,parents=True)
    graph = neighbors(obs)
    direct = None
    gain = .05
    if tag=='slopeJet':
        from slope_jet import directions
        gain = .2
        if arm!='firm':
            direct = directions(args,net,obs,arm)
    results = [repair(net,model,obs[mask[:,k]],k,radius,'retain' if arm=='firm' else arm,
                      restrict(graph,mask[:,k]),gain=gain,
                      derivatives=None if direct is None else (direct,mask[:,k])) for k in ids]
    allowed = tuple(f'moe.experts.{i}.decoder.' for i in ids)
    for key0,value in net.state_dict().items():
        if not key0.startswith(allowed) and not torch.equal(value,original[key0]):
            raise ValueError('Unexpected change in frozen parameters')
    w,_,_ = fit(net,obs)
    meta = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                update=arm,weight=digest(w),observations=digest(x))
    save_state(dest/'inverse.pth',dict(**meta,decoders={k:net.moe.experts[k].decoder.state_dict() for k in ids}))
    table(dest/'training.csv',[dict(**meta,**t) for t in results])


if __name__=='__main__':
    p = arguments()
    p.add_argument('arm',choices=['local','retain','guard','firm','jet','identity','teacher'])
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
