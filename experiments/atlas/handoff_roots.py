"""Keep one crossing pool for a family of gates and unchanged local coordinates."""
import copy

import torch
from torch import nn

from arc_search import collect
from braid_eval import search_gate
from fiber_fit import frozen
from handoff_fit import load
from handoff_split import MODES,mapping
from pact_common import Union,points
from pact_members import membership
from verify import encode


class ParentScores(nn.Module):
    """Screen all active children under their common parent, only for root search."""
    def __init__(self,model,K):
        super().__init__()
        self.gate = model.moe.gate
        self.register_buffer('index',mapping(model))
        self.K = K

    def forward(self,h):
        s = self.gate(h)
        return s.new_full((len(h),self.K),-torch.inf).scatter_reduce_(
            1,self.index.expand_as(s),s,reduce='amax')


def unchanged(a,b):
    old,new = a.state_dict(),b.state_dict()
    if old.keys()!=new.keys() or any(not torch.equal(new[k],v) for k,v in old.items()):
        raise ValueError('Unexpected change to inherited parameters.')


def models(cfg,base,original):
    result = {}
    for tag in cfg.modes:
        m = load(cfg,base,tag)
        unchanged(original.autoencoder,m.autoencoder)
        parent = mapping(m)
        for i,j in enumerate(parent.tolist()):
            unchanged(original.moe.experts[j],m.moe.experts[i])
        if tag=='base':
            unchanged(original,m)
        elif hasattr(m.moe.gate,'parent'):
            unchanged(original.moe.gate,m.moe.gate.parent)
        result[tag] = m
        fit = load(cfg,base,tag+'_fit')
        frozen(m,fit)
        result[tag+'_fit'] = fit
    return result


def search(cfg,base,bank):
    origin = bank['base']
    gates = [search_gate(cfg,base,origin)]
    # Screen the same parent domains when evaluating additional max-preserving splits.
    if getattr(cfg,'reference_fit',None):
        for tag in MODES:
            if tag not in bank:
                gates.append(ParentScores(load(cfg,base,tag).double(),origin.moe.n_experts))
    gates += [ParentScores(m,origin.moe.n_experts) for k,m in bank.items() if not k.endswith('_fit')]
    probe = copy.deepcopy(origin)
    probe.moe.gate = Union(gates)
    return probe


def common(bank,probe,x,buf,unit,orbit):
    cache,_ = collect(probe,x,buf,unit,4,.5)
    q,k = points(bank['base'],cache,buf,unit,orbit)
    return q,k


def decisions(s,e,parent,k):
    """A hit in both children counts once in the parent-pair comparison."""
    if s.ndim!=3 or s.shape[1]!=2 or e.shape!=s.shape or s.size(2)!=len(parent) or len(s)!=len(k):
        raise ValueError('Unpaired root candidates.')
    active = s.amax(2,keepdim=True)-s<.5
    same = active.all(1)
    children = same&(parent[None]==k[:,None])
    top = s.argmax(2)
    hit = children.any(1)
    other = ~same.any(1)
    good = ((e<=.05)&active).any(2).all(1)
    accurate = e.gather(2,top[:,:,None]).squeeze(2)<=.05
    owned = (parent[top]==k[:,None]).all(1)&(top[:,0]==top[:,1])
    distinct = (top[:,0]!=top[:,1])&accurate.all(1)
    return dict(hit=hit,owned=owned,good=good,distinct=distinct,apart=other,
                accurate=accurate.all(1),copies=children.sum(1))


def attribution(first,now,keep):
    old = first['hit']&keep
    live = now['hit']&keep
    lost = old&~live
    clean = lost&now['distinct']
    a = dict(before=old,after=live,owned=now['owned']&keep,lost=lost,gained=live&~old,
             lost_covered=lost&now['good'],lost_accurate=lost&now['accurate'],
             accepted=clean,disjoint=clean&now['apart'],lost_uncovered=lost&~now['good'],
             old_accurate=old&now['accurate'],old_distinct=old&now['distinct'],
             old_uncovered=old&~now['good'])
    return dict(pool=int(keep.sum()),copies=int(now['copies'][keep].sum()),
                **{key:int(value.sum()) for key,value in a.items()})


@torch.no_grad()
def compare(bank,q,k,unit):
    """The shared encoder, inherited chart labels and all local coordinates are fixed."""
    if next(iter(bank),None)!='base':
        raise ValueError('The first evaluation mode must be base.')
    dist = (q[::2]-q[1::2]).norm(dim=1)*unit
    h = encode(bank['base'],q)
    original = torch.stack([e.encoder(h) for e in bank['base'].moe.experts],1)
    rows = []
    for tag,model in bank.items():
        parent = mapping(model)
        z = torch.stack([e.encoder(h) for e in model.moe.experts],1)
        if not torch.equal(z,original[:,parent]):
            raise ValueError('Changed local coordinates.')
        if len(k):
            s,e = membership(model,q,unit)
        else:
            s = e = q.new_empty((0,len(parent)))
        d = decisions(s.view(len(k),2,len(parent)),e.view(len(k),2,len(parent)),parent,k)
        if tag=='base':
            first = d
        for cut in (0.,.01,.05,.1):
            rows.append(dict(tag=tag,cutoff=cut,**attribution(first,d,dist>cut)))
    return rows
