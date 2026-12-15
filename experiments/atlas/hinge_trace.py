"""Pair the two branch responses at every shared gate tie across model variants."""
import math

import torch

from chart_boundary import branches,locate
from segment_contact import brackets
from segment_eval import member
from verify import encode


STATES = ('ok','inaccurate','outside','both')


def routing(net):
    # The time embedding also affects where a switch occurs.
    return {k:v for k,v in net.state_dict().items()
            if not k.startswith(('moe.experts.','autoencoder.decoder.'))}


@torch.no_grad()
def classify(models,values,vel,unit):
    """Locate once. Keep both branches in bracket order, including hidden switches."""
    if not models or not math.isfinite(unit) or unit<=0:
        raise ValueError('Expected a nonempty bank and a positive scale.')
    ref = next(iter(models.values()))
    original = routing(ref)
    for net in models.values():
        current = routing(net)
        if (type(net.moe.gate)!=type(ref.moe.gate) or
                getattr(net.moe.gate,'scale',None)!=getattr(ref.moe.gate,'scale',None) or
                original.keys()!=current.keys() or
                any(not torch.equal(v,current[k]) for k,v in original.items())):
            raise ValueError('Contact pairing needs the same encoder and gate.')

    def scores(x):
        return ref.moe.gate(encode(ref,x))

    labels = torch.cat([scores(x).argmax(1) for x in values.flatten(0,1).split(1024)])
    pair,sub,_ = brackets(values,vel,labels.reshape(values.shape[:2]))
    if not len(pair):
        raise ValueError('No switches in the selected trajectories.')
    p,_,ok,_ = locate(scores,sub,pair,'hermite')
    if not ok.any():
        raise ValueError('No visible chart contacts.')
    p,pair = p[ok],pair[ok]
    cases = {}
    for tag,net in models.items():
        y = branches(net,p,pair)
        inside = member(net,y.flatten(0,1),pair.repeat_interleave(2,0)).view(-1,2)
        inaccurate = (y-p[:,None]).norm(dim=2)*unit>.05
        cases[tag] = (inaccurate.long()+2*(~inside).long()).cpu()
    return cases


def compare(cases,reference='band'):
    """Rows are previous states, columns current states. Each tie has two directions."""
    if reference not in cases:
        raise ValueError('Missing reference model.')
    old = cases[reference]
    rows = []
    for tag,new in cases.items():
        if (old.shape!=new.shape or new.ndim!=2 or new.size(1)!=2 or
                new.dtype!=torch.long or ((new<0)|(new>3)).any()):
            raise ValueError('Invalid directional states.')
    for tag,new in cases.items():
        matrix = torch.bincount((4*old+new).flatten(),minlength=16).view(4,4)
        n = matrix.sum(0)
        row = dict(tag=tag,reference=reference,valid=len(new),failed=int(n[1:].sum()),
                   inaccurate=int(n[1]+n[3]),outside=int(n[2]+n[3]),
                   recovered=int(matrix[1:,0].sum()),added=int(matrix[0,1:].sum()))
        row.update({f'{a}_to_{b}':int(matrix[i,j])
                    for i,a in enumerate(STATES) for j,b in enumerate(STATES)})
        rows.append(row)
    return rows


def trace(models,values,vel,unit,reference='band'):
    return compare(classify(models,values,vel,unit),reference)
