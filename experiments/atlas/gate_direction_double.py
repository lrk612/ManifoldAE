"""Check numerical sensitivity without changing declared tolerances or fitted weights."""
import torch
from connected_fit import inputs
from gate_direction import prepare
from pilot import OUT
from report import table
from scale_eval import options,tests
from scale_fit import build
from transition_check import transition_check


@torch.no_grad()
def main(cfg):
    net,_,x,scale,_,ds = inputs(cfg)
    models = prepare(cfg,build(net,x,cfg.fit),x)
    for m in models.values():
        m.double()
    dest = OUT/cfg.tag
    dest.mkdir(exist_ok=False,parents=True)
    records = []
    for fresh,seeds in [(False,[20261218,20261225]),(True,[20270218,20270225])]:
        cfg.fresh,cfg.seeds = fresh,seeds
        for split,tracks in tests(cfg,ds):
            for tag,m in models.items():
                stats = transition_check(m,tracks.double(),scale)
                records.append(dict(split=split,tag=tag,**stats))
            print(split,flush=True)
    table(dest/'double.csv',records)


if __name__=='__main__':
    main(options(spatial=True))
