"""Evaluate fixed-support decoder fits using unordered training observations."""
import math
import sys

import torch

from direction_mesh import main
from observed_step import variants
from segment_mesh import mesh as calibrated
from weld_fit import bank,fit as paired
from weld_smooth import fit as regularized


@torch.no_grad()
def mesh(net,x,normal,smooth=False):
    if normal:
        ref = calibrated(net,x,True)[0]['normal'].double()
    else:
        ref = variants(net,x)[0]['raw_safe'].double()
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    fit = regularized if smooth else paired
    maps,rows = fit(ref,[x.double()[:,None]],unit)
    if any(r['ties'] for r in rows):
        raise ValueError('Unexpected temporal supervision.')
    return {k:m.float() for k,m in bank(ref,maps).items()},rows


if __name__=='__main__':
    flags = ('--normal','--smooth')
    normal,smooth = [flag in sys.argv for flag in flags]
    for flag in flags:
        if flag in sys.argv:
            sys.argv.remove(flag)
    main(lambda net,x:mesh(net,x,normal,smooth))
