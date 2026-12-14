"""Fit only on training observations and visible Hermite switches, then freeze the maps."""
import sys

import torch

import bounded_shift as shift
import direction_mesh
import landing_fit
import observed_step
from pilot import OUT
import return_tracks
import scale_data
from scale_fit import identity


def signature(net,x):
    return identity(net,x),[float(e.encoder.strength) for e in net.moe.experts]


@torch.no_grad()
def tracks(cfg,models,x,*,solver=landing_fit.fit_chart,tags=landing_fit.TAGS):
    ref = models['base']
    if cfg.weights:
        saved = torch.load(OUT/cfg.weights/'fields.pth',map_location='cpu',weights_only=True)
        if saved['identity']!=signature(ref,x) or tuple(saved['maps'])!=tags:
            raise ValueError('Changed baseline or fields.')
        variants = dict(base=ref)
        for tag,items in saved['maps'].items():
            layers = [shift.Shift(**item) for item in items]
            variants[tag] = shift.install(ref,dict(field=layers))['field']
        return variants,[]
    if cfg.check!='training':
        raise ValueError('Fit training maps before evaluating trajectories.')
    paths = [t.to(x) for t in scale_data.training(cfg,x,tracks_only=True)]
    points = torch.unique(torch.cat([t.flatten(0,1) for t in paths]),dim=0)
    variants,log = landing_fit.compare(ref,points,paths,x,solver=solver,tags=tags)
    # Training audit creates its own output directory. Persist the fitted maps
    # next to the training folder to avoid conflicting with that creation.
    folder = OUT/(cfg.tag+'_weights')
    folder.mkdir(parents=True,exist_ok=False)
    maps = {key:[e.decoder.shift.cpu().state_dict() for e in model.moe.experts]
            for key,model in variants.items() if key!='base'}
    torch.save(dict(identity=signature(ref,x),maps=maps),folder/'fields.pth')
    for v in variants.values():
        v.to(x)
    return variants,log


def mesh(net,x):
    base = observed_step.variants(net,x)[0]['raw_safe']
    return landing_fit.compare(base,x)


if __name__=='__main__':
    mode = sys.argv.pop(1)
    if mode=='mesh':
        direction_mesh.main(mesh)
    elif mode=='tracks':
        return_tracks.main(tracks,extra=(20270418,20270425))
    else:
        raise ValueError('Expected tracks or mesh.')
