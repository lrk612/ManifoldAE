"""Paired domain and reconstruction checks on the same ordered observations."""
import math

import torch

from verify import encode


def masks(scores,errors):
    if (scores.ndim!=2 or not scores.numel() or scores.shape!=errors.shape
            or scores.device!=errors.device):
        raise ValueError('Expected aligned nonempty [frame, expert] arrays.')
    if not (torch.isfinite(scores)&torch.isfinite(errors)&(errors>=0)).all():
        raise ValueError('Expected finite scores and finite nonnegative errors.')
    raw = scores.amax(1,keepdim=True)-scores<.5
    return raw,raw&(errors<=.05)


@torch.no_grad()
def membership(net,points,unit):
    """Use this model's own experts, including its shared decoder. Unit is scale/sqrt(D)."""
    if (points.ndim!=2 or not points.numel() or not points.is_floating_point()
            or not math.isfinite(unit) or unit<=0 or not len(net.moe.experts)):
        raise ValueError('Expected observations, a positive error scale and at least one expert.')
    scores,errors = [],[]
    for x in points.split(512):
        h = encode(net,x)
        s = net.moe.gate(h)
        y = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)
        if s.shape!=(len(x),len(net.moe.experts)) or y.shape!=(*s.shape,x.size(1)):
            raise ValueError('Unmatched gate, expert or observation dimensions.')
        scores.append(s)
        errors.append((y-x[:,None]).norm(dim=2)*unit)
    output = torch.cat(scores),torch.cat(errors)
    masks(*output)
    return output


def compare(before,after):
    """Track each (frame, expert) and each frame. Expert order must stay fixed."""
    m0,g0 = masks(*before)
    m1,g1 = masks(*after)
    if m0.shape!=m1.shape or m0.device!=m1.device:
        raise ValueError('Use the same observations and chart ordering in both evaluations.')
    c0,c1 = g0.any(1),g1.any(1)
    kept = g0&g1
    # Losses are disjoint. An ejected member is counted once even if its error also rose.
    counts = dict(raw_before=m0,raw_after=m1,raw_lost=m0&~m1,raw_gained=m1&~m0,
                  good_before=g0,good_after=g1,kept=kept,ejected=g0&~m1,
                  degraded=g0&m1&~g1,gained=~g0&g1,
                  covered_before=c0,covered_after=c1,lost_frames=c0&~c1,gained_frames=~c0&c1,
                  swapped_frames=c0&c1&~kept.any(1))
    values = torch.stack([mask.sum() for mask in counts.values()]).tolist()
    return dict(member_n=len(m0),member_K=m0.size(1),
                **{'member_'+k:v for k,v in zip(counts,values)})
