"""Can the observed endpoints witness a collision between two time steps?"""
import torch

from arc_search import pack
from edge_eval import config,setup
from edge_roots import screen
from readout_eval import splits
from report import table
from trust_corners import corners


@torch.no_grad()
def run(cfg):
    if cfg.sample or cfg.train or cfg.parts!=16 or cfg.buffer!=.5:
        raise ValueError('Expected the held-out fine search.')
    folder,bank,x,scale,_,ds = setup(cfg)
    unit = scale/x.size(1)**.5
    log = []
    for split,v in splits(cfg,ds):
        packed = pack([v.double()])
        for tag,net in bank.items():
            found = screen(net,packed,x.double(),unit,cfg,ds,split)
            for k,(pair,_,p,info) in enumerate(found):
                row = corners(net,k,packed,pair,p,unit)
                if row['roots']!=info['inside']:
                    raise ValueError('Missing in-domain roots.')
                log.append(dict(split=split,tag=tag,expert=k,**row))
            print(split,tag,*[sum(r[f] for r in log if r['split']==split and r['tag']==tag)
                              for f in ('roots','full','violated','full_clean')],flush=True)
    table(folder/'corners.csv',log)


if __name__=='__main__':
    run(config())
