"""Run the full denoising, reconstruction and transition checks for the implicit inverse."""
from functools import partial

from domain_bound import build
from implicit_check import trained,Projected
from inverse_audit import arguments,audit
from overlap_return import Return


def constrained(early,state,saved,p,device,steps=3,fraction=.1):
    source,record = trained(state,saved,p,device,fraction)
    print('constraint',record,flush=True)
    net = build(early,state,saved,device)
    shared = net.autoencoder.dec = source.autoencoder.dec
    if isinstance(shared,Projected):
        for e,trained_expert in zip(net.moe.experts,source.moe.experts):
            radius = trained_expert.decoder.radius
            e.decoder = Return(e.encoder,e.decoder,shared,radius,steps)
    return net


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--updates',type=int,default=3)
    parser.add_argument('--fraction',type=float,default=.1)
    cfg = parser.parse_args()
    audit(cfg,partial(constrained,steps=cfg.updates,fraction=cfg.fraction))
