"""Fit a target chart to frozen source values and derivatives at training switches."""
import copy

import torch

from chart_conditional import penalty as conditional
from chart_tracks import crossing
from step_overlap import differential
from verify import encode


TAGS = ('noise_cov','transfer','tangent')


@torch.no_grad()
def _incoming(net,pool,source):
    """Use the original gate and codes, even when the source decoder was refitted."""
    points,_,links = pool
    ref = copy.deepcopy(net).double().eval()
    src = ref if source is None else copy.deepcopy(source).double().eval()
    h = torch.cat([encode(ref,x) for x in points.double().split(512)])
    logits = ref.moe.gate(h)
    owner = logits.argmax(1)
    incoming = [[] for _ in ref.moe.experts]
    for i,e in enumerate(ref.moe.experts):
        edges = crossing(logits,links,i)
        if not len(edges):
            continue
        # Both endpoints go to the other chart, once per directed edge.
        target = (owner[edges].sum(1)-i).repeat_interleave(2)
        z = e.encoder(h[edges.flatten()])
        def decode(u):
            return src.autoencoder.decode(src.moe.experts[i].decoder(u))
        y,T = differential(decode,z)
        for j in target.unique().tolist():
            mask = target==j
            incoming[j].append((y[mask],T[mask]))
    return incoming


def terms(net,pool,source=None):
    """Penalty callback for chart_tracks.variants, with fixed incoming frames."""
    incoming = _incoming(net,pool,source)

    @torch.no_grad()
    def penalty(base,expert,local,x,z,w,radius):
        G,H,info = conditional(base,expert,local,x,z,w,radius)['noise_cov']
        j = next(k for k,e in enumerate(base.moe.experts) if e is expert)
        info = dict(info,jet_points=0,jet_c0=0.,jet_c1=0.)
        if not incoming[j]:
            return {tag:(G,H,info.copy()) for tag in TAGS}
        y,T = (torch.cat(v) for v in zip(*incoming[j]))
        norm2 = T.square().sum((1,2))
        if not torch.isfinite(norm2).all() or (norm2<=0).any():
            raise ValueError('Undefined relative transition error for a degenerate source.')

        def residual(u):
            code = expert.encoder(encode(base,u))
            return local.design(code),base.autoencoder.decode(expert.decoder(code))-u

        # Push just the d source directions through the target, never a D-by-D Jacobian.
        jets = []
        for v in T.unbind(2):
            (A,r),dr = torch.func.jvp(residual,(y,),(v,))
            jets.append(dr)
        dA,dr = (torch.stack(v,1) for v in zip(*jets))
        info.update(jet_points=len(y),jet_c0=float(r.square().sum(1).mean().sqrt()/radius),
                    jet_c1=float((dr.square().sum((1,2))/norm2).mean().sqrt()))
        # Each endpoint contributes 4 (||A W + r||² + (.025 R)² ||dA W + dr||² / ||T||²).
        G0,H0 = G+4*(A.T@A),H-4*(A.T@r)
        weight = 4*(.025*radius)**2/norm2
        lhs = (dA*weight[:,None,None]).flatten(0,1).T
        G1,H1 = G0+lhs@dA.flatten(0,1),H0-lhs@dr.flatten(0,1)
        return {'noise_cov':(G,H,info.copy()),'transfer':(G0,H0,info.copy()),
                'tangent':(G1,H1,info)}

    return penalty
