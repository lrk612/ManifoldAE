"""Replace the low-order constraint with a smooth fitted normal field."""
import torch
from torch import nn

from pilot import OUT
from coverage_probe import checkpoint
from domain_bound import build
from implicit_check import Projected,prepare_return
from implicit_grid import audit
from implicit_guard import guarded
from implicit_mix import Supported,supported
from inverse_audit import arguments
from normal_field import fit
from overlap_inverse import Clean,frame
from overlap_residual import points
from report import table
from tangent_direct import data
from transport_fit import family
from verify import encode


@torch.no_grad()
def source_model(state,saved,p,device):
    net = build(nn.Identity(),state,saved,device).double()
    x = net.autoencoder.coordinates(p.raw)
    b,r = frame(x,state['d'])
    omega,solved,_ = family(net,x,state['d'],state['seed'],['guard0'],supported)
    dec = net.autoencoder.dec
    dec.omega,dec.readout = omega,solved['guard0']
    return net,x,b,r


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    _,p = data(cfg)
    saved = OUT/cfg.saved/'0.35'
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    source,x,b,r = source_model(state,saved,p,cfg.device)
    test = points(p,cfg.name,96)[0].to(cfg.device)
    large = points(p,cfg.name,384)[0].to(cfg.device)
    results = []
    for band in cfg.band:
        projection = fit(x,b,r,state['seed'],band)
        teacher = build(nn.Identity(),state,saved,cfg.device).double()
        teacher.autoencoder.dec = Projected(source.autoencoder.dec,projection)
        prepare_return(teacher,x,.1)
        net = guarded(nn.Identity(),state,saved,p,cfg.device,source=teacher).double()
        net.moe = Supported(net.moe)
        net.autoencoder.enc = Clean()
        row = audit(net,large)
        h = encode(net,test)
        logits = net.moe.gate(h)
        use = logits.amax(1,keepdim=True)-logits<.5
        f,w = net.moe.expert_outputs(h)
        y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,w.shape)
        norm = (test-test.mean(0)).norm()
        mx = (y-test[:,None]).norm(dim=2)[use].max()*len(test)**.5/norm
        err = ((y*w[:,:,None]).sum(1)-test).norm()/norm
        results.append(dict(name=cfg.name,seed=state['seed'],band=band,
                            train=float((projection(x)-x).norm()/x.norm()),
                            soft=float(err),maximum=float(mx),**row))
        print('field',results[-1],flush=True)
    table(dest/'field.csv',results)


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--band',type=float,nargs='+',default=[1.,3.,6.])
    run(parser.parse_args())
