"""Connectivity of each gate's owner and overlap sets on a shared observation graph."""
from itertools import product

import torch

from arc_limits import connectivity


def summarize(rows,widths,n):
    """Count empty charts in K, but exclude them from the active size range."""
    groups = {(t,d,r):{} for t,d,r in product(widths,(8,24),('owner','support'))}
    for row in rows:
        key = row['tag'],row['degree'],row['role']
        k = row['expert']
        if key not in groups or k in groups[key] or not 0<=k<widths[key[0]]:
            raise ValueError('Unexpected or duplicate graph row.')
        groups[key][k] = row
    result = []
    for (tag,degree,role),group in groups.items():
        K = widths[tag]
        if not K or len(group)!=K:
            raise ValueError('Missing expert connectivity.')
        sizes = [r['points'] for r in group.values() if r['points']]
        pieces = [r['pieces'] for r in group.values()]
        outside = [r['outside'] for r in group.values()]
        if sum(sizes)<n or (role=='owner' and sum(sizes)!=n):
            raise ValueError('Missing or repeated frame assignments.')
        result.append(dict(tag=tag,degree=degree,role=role,K=K,active=len(sizes),
                           pieces=sum(pieces),max_pieces=max(pieces),
                           disconnected=sum(p>1 for p in pieces),points=sum(sizes),
                           outside=sum(outside),max_outside=max(outside),
                           smallest=min(sizes),largest=max(sizes)))
    return result


@torch.no_grad()
def graph_rows(models,buf):
    """The shared encoder is fixed. A decoder-only fit reuses its parent's graph."""
    if 'base' not in models or len(buf[0])<=24:
        raise ValueError('Expected a base gate and at least 25 frames.')
    gates = {t:m for t,m in models.items() if not t.endswith('_fit')}
    for tag,model in models.items():
        if tag in gates:
            continue
        if tag[:-4] not in gates:
            raise ValueError('Missing parent gate.')
        old,new = gates[tag[:-4]].moe.gate,model.moe.gate
        a,b = old.state_dict(),new.state_dict()
        if (type(old)!=type(new) or getattr(old,'scale',None)!=getattr(new,'scale',None)
                or a.keys()!=b.keys() or any(not torch.equal(v,b[k]) for k,v in a.items())):
            raise ValueError('Decoder fit changed the gate.')
    widths = {tag:len(net.moe.experts) for tag,net in gates.items()}
    return summarize(connectivity(gates,buf),widths,len(buf[0]))
