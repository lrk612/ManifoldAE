"""Distinguish nonlinear projection errors from errors made by the fitted MoE."""
import argparse

import torch
from torch import nn

from pilot import OUT
from coverage_probe import checkpoint
from readout_probe import extremes
from report import table
from step_probe import probe
from tangent_direct import restore
from topology import ManifoldDataset,_mesh
from verify import encode


class IdentityProjection(nn.Module):
    """The reference ambient field is normalized to unit mean square."""
    def forward(self,x,sigma):
        return 8*x


@torch.no_grad()
def audit(state,device):
    name = state['name']
    net = restore(nn.Identity(),state,False).double().to(device)
    raw,tangent = _mesh(name,128)[:2]
    a = torch.as_tensor(ManifoldDataset(name,high_dim=64,seed=1).projection_matrix,
                        device=device,dtype=torch.double)
    points = torch.as_tensor(raw,device=device)@a.T
    basis = torch.linalg.qr(a@torch.as_tensor(tangent,device=device),mode='reduced').Q
    base = net.autoencoder
    # Use the same patch assignment and polynomial coefficients for position.
    base.enc.field = base.enc.curve*8
    def project(x):
        return base.q+base.radius*(encode(net,x)@base.axes.T)/8
    errors,derivatives = [],[]
    for x,b in zip(points.split(256),basis.split(256)):
        jac = []
        for v in b.unbind(2):
            y,dy = torch.func.jvp(project,(x,),(v,))
            jac.append(dy-v)
        errors.append((y-x).norm(dim=1)/base.radius)
        derivatives.append(extremes(torch.stack(jac,1))[1])
    err,ratio = torch.cat(errors),torch.cat(derivatives)
    row = dict(n=len(points),rms=float(err.square().mean().sqrt()),worst=float(err.max()),
               over=int((ratio>=1).sum()),p95=float(ratio.quantile(.95)),peak=float(ratio.max()))
    if state['field']=='ambient':
        # No retraining. This control is defined only for the ambient field.
        base.enc = IdentityProjection()
        stats = probe(net,points,basis)
        y = torch.cat([net(.99*x,x.new_full((len(x),1),.99),hard=True)[0]
                       for x in points.split(512)])
        row.update(direct_hard=float((y-points).norm(dim=1).square().mean().sqrt()/base.radius),
                   direct_soft_bad=stats['soft_bad'],direct_soft_max=stats['soft_max'],
                   direct_domain_bad=stats['domain_bad'],direct_domain_max=stats['domain_max'])
    return row


def run(cfg):
    for tag in cfg.models:
        folder = OUT/tag
        dest = folder/'check/layers.csv'
        if dest.exists():
            raise FileExistsError(dest)
        record = audit(checkpoint(folder/'model.pth'),cfg.device)
        print(tag,record,flush=True)
        table(dest,[record])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('models',nargs='+')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(p.parse_args())
