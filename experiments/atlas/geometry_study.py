"""Apply a training-only chart refinement, with the same fixed routing in all runs."""
import sys
import torch

import direction_mesh
import observed_step
import return_tracks
import scale_data


def main(compare,mode):
    @torch.no_grad()
    def tracks(cfg,models,x):
        runs = scale_data.training(cfg,x,tracks_only=True)
        points = torch.unique(torch.cat([u.flatten(0,1) for u in runs]),dim=0).to(x)
        return compare(models['base'],points)

    def mesh(net,x):
        base = observed_step.variants(net,x)[0]['raw_safe']
        return compare(base,x)

    if mode=='tracks':
        return_tracks.main(tracks,extra=(20270314,20270321))
    elif mode=='mesh':
        direction_mesh.main(mesh)
    else:
        raise ValueError('Expected tracks or mesh.')


if __name__=='__main__':
    method = sys.argv.pop(1)
    if method=='planes':
        from midplane import compare
    elif method=='curvature':
        from curvature_step import compare
    elif method=='surface':
        from shared_surface import compare
    else:
        raise ValueError('Unknown chart method.')
    main(compare,sys.argv.pop(1))
