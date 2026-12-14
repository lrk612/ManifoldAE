"""Keep the previously valid observations and graph secants on selected training domains."""
import argparse
import math
import torch

from arc_access import alternatives,conflicts
from arc_search import knots,tracks
from chart_regression import install
from pilot import OUT
from receiver_eval import config,setup
from receiver_fit import Extension,coverage,propose,signature
from receiver_guard import protect
from receiver_match import match
from receiver_sites import archive
from report import rows,table
from verify import encode


def load(cfg,x,bank):
    saved = torch.load(OUT/cfg.projection/'protect.pth',map_location='cpu',weights_only=True)
    base = bank['base']
    if saved['signature']!=signature(bank['target'],x):
        raise ValueError('Different source fit.')
    for tag,states in saved['layers'].items():
        layers = [Extension(**{k:v.to(x.device) for k,v in state.items()}) for state in states]
        net = install(base,layers,x.size(1))
        net.moe.gate = bank['target'].moe.gate
        bank[tag] = net
    return bank


@torch.no_grad()
def train(cfg):
    if not cfg.train:
        raise ValueError('Use the training archive only.')
    folder,bank,x,scale,_,ds = setup(cfg)
    unit = scale/math.sqrt(x.size(1))
    base,model = bank['base'],bank['target']
    (_,v), = tracks(cfg,x,ds)
    packed,cache = archive(base,v,cfg.search,'train')
    pts,ids,edges = packed
    group = conflicts(base,packed,cache,unit)
    source,dest,left = propose(group)
    samples = knots(edges,4)
    # The fit drops unmatched edges. Protect exactly the same receiving sites.
    stats, = rows(OUT/cfg.decoders/'match.csv')
    if len(left)!=int(stats['requested']):
        raise ValueError('Changed training crossing proposals.')
    if len(left)!=int(stats['matched']):
        s,e = alternatives(base,samples,unit)
        keep,_,_ = match(ids,pts,s,e,source,dest,left,group[4].flatten())
        if len(keep)!=int(stats['matched']):
            raise ValueError('Changed receiver matching.')
        dest,left = dest[keep],left[keep]
    h = encode(base,pts)
    logits = base.moe.gate(h)
    moved = torch.cat([model.moe.gate(t) for t in h.split(1024)])
    old = logits.amax(1,keepdim=True)-logits<.5
    use = moved.amax(1,keepdim=True)-moved<.5
    records,counts,archive_weights = [],[],{}
    for tag,support in [('old',old),('union',old|use)]:
        layers = []
        for k,expert in enumerate(base.moe.experts):
            layer = model.moe.experts[k].decoder.correction
            add = samples[torch.searchsorted(ids,left[dest==k])].flatten(0,1)
            mask = support[:,k]
            obs = pts[mask]
            f,z = expert(h[mask])
            codes = expert.encoder(encode(base,add)) if len(add) else z[:0]
            residual = base.autoencoder.decode(f)-obs
            new,log = protect(layer,codes,z,obs,residual,unit)
            if log['added'] or log['lost']:
                raise ArithmeticError('Unprotected local geometry.')
            records.append(dict(tag=tag,expert=k,incoming=len(add),**log))
            layers.append(new)
        corrected = install(base,layers,x.size(1))
        summary = coverage(conflicts(corrected,packed,cache,unit),tag)
        counts.extend(summary)
        print(summary[2],sum(r['raw_added'] for r in records if r['tag']==tag),flush=True)
        archive_weights[tag] = [m.cpu().state_dict() for m in layers]
    torch.save(dict(layers=archive_weights,signature=signature(model,x)),folder/'protect.pth')
    table(folder/'protect.csv',records)
    table(folder/'coverage.csv',counts)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--search',required=True)
    train(config(p))
