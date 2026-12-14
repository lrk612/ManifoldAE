"""Screen observed planar chords blindly, then compare to a fine root search."""
import torch

from arc_search import candidates,pack
from edge_eval import config,setup
from edge_roots import screen
from readout_eval import splits
from report import table
from spatial_fit import margins
from verify import encode


def match(pair,proposal,both,count):
    """Measure precision on unique edge pairs, recall on both pairs and roots."""
    def key(idx):
        a,b = idx.sort(dim=1).values.T
        if ((a<0)|(a>=b)|(b>=count)).any():
            raise ValueError('Invalid time-edge pair.')
        return a*count+b
    gold = key(pair)
    distinct = torch.unique(gold)
    for tag,mask in [('both',both),('either',torch.ones_like(both))]:
        use = torch.unique(key(proposal[mask]))
        hits = torch.isin(distinct,use)
        yield dict(rule=tag,roots=len(pair),pairs=len(distinct),proposed=len(use),
                   found=int(hits.sum()),detected=int(torch.isin(gold,use).sum()))


def blind(net,packed):
    """One straight chord per recorded edge. The fine trajectory is unavailable."""
    x,ids,_ = packed
    h = torch.cat([encode(net,v) for v in x.split(512)])
    domain = margins(net,h)>0
    end = torch.stack((ids,ids+1),1)
    result = []
    for k,expert in enumerate(net.moe.experts):
        inside = domain[:,k][end]
        eligible = torch.where(inside.any(1))[0]
        if len(eligible)<2:
            pairs = ids.new_empty((0,2))
        else:
            z = expert.encoder(h)
            ab,_ = candidates(ids[eligible],z[end[eligible]])
            pairs = eligible[ab]
        result.append((pairs,inside[pairs].all(2).all(1)))
    return result


@torch.no_grad()
def run(cfg):
    if cfg.sample or cfg.train or cfg.parts!=16 or cfg.buffer!=.5 or cfg.tags!=['project']:
        raise ValueError('Use the held-out constrained fit and fine search.')
    folder,bank,x,scale,_,ds = setup(cfg)
    unit = scale/x.size(1)**.5
    net = bank['project']
    log = []
    for split,v in splits(cfg,ds):
        packed = pack([v.double()])
        proposals = blind(net,packed)
        found = screen(net,packed,x.double(),unit,cfg,ds,split)
        for k,((proposal,both),(pair,_,_,_)) in enumerate(zip(proposals,found)):
            for r in match(pair,proposal,both,len(packed[1])):
                log.append(dict(split=split,expert=k,**r))
        for rule in ('both','either'):
            group = [r for r in log if r['split']==split and r['rule']==rule]
            print(split,rule,*[sum(r[f] for r in group) for f in
                              ('roots','pairs','proposed','found','detected')],flush=True)
    table(folder/'chords.csv',log)


if __name__=='__main__':
    run(config())
