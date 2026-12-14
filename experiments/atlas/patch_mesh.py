"""Transfer local coefficient repair to unordered clouds, without trajectories."""
import math
import sys

import torch

from direction_mesh import main
from observed_step import variants
from patch_fit import fit
from segment_mesh import mesh as calibrated
from weld_fit import bank
from weld_smooth import fit as initial


@torch.no_grad()
def mesh(net,x,normal):
    if normal:
        ref = calibrated(net,x,True)[0]['normal'].double()
    else:
        ref = variants(net,x)[0]['raw_safe'].double()
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    runs = [x.double()[:,None]]
    start,_ = initial(ref,runs,unit)
    models,rows = fit(ref,runs,start['secant'],unit)
    if any(r['ties'] for r in rows):
        raise ValueError('Unexpected temporal supervision.')
    return {k:m.float() for k,m in bank(ref,models).items()},rows


if __name__=='__main__':
    normal = '--normal' in sys.argv
    if normal:
        sys.argv.remove('--normal')
    main(lambda net,x:mesh(net,x,normal))
