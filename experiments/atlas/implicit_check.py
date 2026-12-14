"""Compare a shared level-set projection with fixed-point inversion in the experts."""
import torch
from torch import nn

from pilot import OUT
from coverage_probe import checkpoint
from domain_bound import build
from implicit_fit import fit
from inverse_audit import arguments
from overlap_inverse import Clean,outputs
from overlap_residual import points,decompose
from overlap_return import attach
from report import table
from tangent_direct import data
from transport_fit import family
from verify import encode


class Projected(nn.Module):
    def __init__(self,decoder,level):
        super().__init__()
        self.decoder = decoder
        self.level = level

    def forward(self,h):
        y = self.decoder(h)
        return self.level(y).to(h)


@torch.no_grad()
def trained(state,saved,p,device,fraction=0.,damping=0.,weighting=None):
    net = build(nn.Identity(),state,saved,device).double()
    x = net.autoencoder.coordinates(p.raw)
    level,row = fit(x,state['d'],damping=damping)
    omega,solved,_ = family(net,x,state['d'],state['seed'],['guard0'],weighting)
    dec = net.autoencoder.dec
    dec.omega,dec.readout = omega,solved['guard0']
    if level is not None:
        net.autoencoder.dec = Projected(dec,level.to(device))
    # Preserve the tested tangent fit unchanged when the rank screen fails.
    prepare_return(net,x,fraction)
    return net,row


def prepare_return(net,x,fraction):
    attach(net,x,0)
    if fraction:
        h = 8*x
        logits = net.moe.gate(h)
        use = logits.amax(1,keepdim=True)-logits<.5
        for k,e in enumerate(net.moe.experts):
            z = e.encoder(h[use[:,k]])
            radius = float((z-z.mean(0)).norm()/len(z)**.5)
            e.decoder.radius = max(e.decoder.radius,fraction*radius)


def step(net,n):
    for expert in net.moe.experts:
        expert.decoder.steps = n if isinstance(net.autoencoder.dec,Projected) else 0


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    _,p = data(cfg)
    dest = OUT/cfg.dest
    dest.mkdir(exist_ok=False,parents=True)
    net,record = trained(state,OUT/cfg.saved/'0.35',p,cfg.device,cfg.fraction)
    record['fraction'] = cfg.fraction
    table(dest/'constraint.csv',[record])
    test,basis = [v.to(cfg.device) for v in points(p,cfg.name)]
    net.autoencoder.enc = Clean()
    h = encode(net,test)
    g = net.moe.gate(h)
    use = g.amax(1,keepdim=True)-g<.5
    radius = (test-test.mean(0)).norm()/len(test)**.5
    rows = []
    for n in (0,1,3,7):
        step(net,n)
        f = outputs(net.moe,h)
        y = torch.cat([net.autoencoder.decode(v) for v in f.flatten(0,1).split(4096)])
        y = y.unflatten(0,g.shape)
        err = (y-test[:,None]).norm(dim=2)
        mix = (y*g.softmax(1)[:,:,None]).sum(1)
        row = dict(name=cfg.name,seed=state['seed'],steps=n,actual=net.moe.experts[0].decoder.steps,
                   maximum=float(err[use].max()/radius),
                   hard=float(err.gather(1,g.argmax(1,keepdim=True)).norm()/len(test)**.5/radius),
                   soft=float((mix-test).norm()/len(test)**.5/radius),**decompose(net,test,basis))
        print(cfg.name,state['seed'],n,record['degree'],row['lost'],row['hard'],row['soft'],
              row['maximum'],flush=True)
        rows.append(row)
    table(dest/'position.csv',rows)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--fraction',type=float,default=0.)
    run(p.parse_args())
