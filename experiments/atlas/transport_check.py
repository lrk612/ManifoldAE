"""Fit and screen shared readouts on the fixed two-dimensional atlas."""
import torch

from pilot import OUT
from compact_test import paired
from coverage_probe import checkpoint
from domain_bound import build
from inverse_audit import arguments
from overlap_inverse import Clean,outputs
from overlap_residual import decompose,points
from pair_eval import groups
from report import table
from step_overlap import overlap
from tangent_direct import data
from transport_fit import family
from verify import encode


MODES = ['plain0','plain1','plain2','guard0','guard1','guard2']


@torch.no_grad()
def screen(cfg,construct=family):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    _,p = data(cfg)
    path = OUT/cfg.dest
    path.mkdir(exist_ok=False,parents=True)
    def model():
        return build(torch.nn.Identity(),state,OUT/cfg.saved/'0.35',cfg.device)
    train = model().double()
    x = train.autoencoder.coordinates(p.raw)
    omega,variants,count = construct(train,x,state['d'],state['seed'],cfg.modes)
    print('training pairs',count,flush=True)
    del train
    # All readouts are frozen before any mesh or paired-noise checks.
    seq,factor = groups(cfg,p)
    original = model()
    sample = seq['test'].to(p.a)
    small = sample[torch.linspace(0,len(sample)-1,512,device=sample.device).long()]
    test,basis = points(p,cfg.name)
    results = []
    for mode,w in variants.items():
        net = model()
        dec = net.autoencoder.dec
        dec.omega,dec.readout = omega,w
        v0,v = paired(original,net,small,factor)
        net.double()
        q = test[:64].to(x)
        exact = 8*net.autoencoder.coordinates(q)
        if not (encode(net,q)-exact).abs().max()<=1.e-10:
            raise ValueError('Wrong endpoint.')
        net.autoencoder.enc = Clean()
        net.cpu()
        h = encode(net,test)
        logits = net.moe.gate(h)
        f = outputs(net.moe,h)
        y = torch.cat([net.autoencoder.decode(a) for a in f.flatten(0,1).split(4096)])
        y = y.unflatten(0,logits.shape)
        err = (y-test[:,None]).norm(dim=2)
        radius = (test-test.mean(0)).norm()/len(test)**.5
        soft = (y*logits.softmax(1)[:,:,None]).sum(1)
        support = logits.amax(1,keepdim=True)-logits<.5
        row = dict(name=cfg.name,seed=state['seed'],mode=mode,training=count,
                   norm=float(w.norm()),v_before=v0,v_after=v,
                   hard=float(err.gather(1,logits.argmax(1,keepdim=True)).norm()/len(test)**.5/radius),
                   soft=float((soft-test).norm()/len(test)**.5/radius),
                   maximum=float(err[support].max()/radius),**decompose(net,test,basis),
                   **overlap(net,test))
        results.append(row)
        print(cfg.name,state['seed'],mode,row['lost'],row['triple_c1_max'],row['soft'],v,flush=True)
    table(path/'test.csv',results)


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--modes',choices=MODES,nargs='+',default=MODES)
    screen(parser.parse_args())
