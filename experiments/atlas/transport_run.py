"""Use only training observations and save one correction per expert."""
import torch

from bounded_shift import Shift
from code_transport import TAGS,install,train
from connected_fit import inputs
from junction_eval import run
from landing_study import signature
from pilot import OUT
from report import table
from scale_data import training
from scale_eval import options
from scale_fit import build


@torch.no_grad()
def fit(cfg):
    net,_,x,_,_,_ = inputs(cfg)
    ref = build(net,x,cfg.fit)['base']
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    paths = [t.to(x) for t in training(cfg,x,tracks_only=True)]
    maps,records,audit = train(ref,x,paths)
    table(dest/'fit.csv',records)
    table(dest/'audit.csv',audit)
    state = {key:[m.cpu().state_dict() for m in items] for key,items in maps.items()}
    torch.save(dict(signature=signature(ref,x),maps=state),dest/'weights.pth')


def restore(cfg,base,x):
    state = torch.load(OUT/cfg.weights/'weights.pth',map_location='cpu',weights_only=True)
    if state['signature']!=signature(base,x) or tuple(state['maps'])!=TAGS:
        raise ValueError('Invalid training observations or expert weights.')
    result = dict(base=base)
    for tag,items in state['maps'].items():
        result[tag] = install(base,[Shift(**v).to(x) for v in items])
    return result


if __name__=='__main__':
    cfg = options(spatial=True)
    if cfg.weights:
        run(cfg,restore)
    else:
        fit(cfg)
