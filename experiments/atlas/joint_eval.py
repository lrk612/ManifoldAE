"""Evaluate joint changes to experts and routing on the same held-out edges."""
import copy

import torch

from admission import audit
from fixed_switches import compare
from graph_limit import limits, trajectory
from verify import encode


@torch.no_grad()
def evaluate(name,models,tracks,scale,train,d):
    """The first model supplies the reference switches and its own point errors."""
    x,edges = trajectory(tracks)
    reference = None
    rows = []
    for tag,net in models.items():
        net.eval()
        errors,logits,soft = [],[],[]
        for pts in x.split(512):
            h = encode(net,pts)
            scores = net.moe.gate(h)
            f = torch.stack([e(h)[0] for e in net.moe.experts],1)
            y = net.autoencoder.decode(f.flatten(0,1)).unflatten(0,scores.shape)
            mix = (y*scores.softmax(1)[...,None]).sum(1)
            errors.append((y-pts[:,None]).square().mean(2).sqrt().cpu()*scale)
            logits.append(scores.cpu())
            soft.append((mix-pts).square().mean(1).cpu())
        error = torch.cat(errors)
        gate = torch.cat(logits).unflatten(0,tracks.shape[:2])
        owner = gate.argmax(-1).flatten()
        chosen = error.gather(1,owner[:,None]).flatten()
        good = chosen<=.05
        if reference is None:
            reference,original_good = gate,good
        stats = limits(error,owner,edges)
        stats.update(compare(error.unflatten(0,tracks.shape[:2]),reference,gate))
        # compare assumes frozen experts. Here each owner uses its own model's decoder.
        stats.update(rescued=int((~original_good&good).sum()),damaged=int((original_good&~good).sum()))
        checks = audit(copy.deepcopy(net).cpu().double(),train.cpu().double(),d)
        rows.append(dict(name=name,tag=tag,K=len(checks),d=d,accepted=sum(r['accepted'] for r in checks),
                         hard=float(chosen.square().mean().sqrt()),soft=float(torch.cat(soft).mean().sqrt()*scale),
                         **stats))
    return rows
