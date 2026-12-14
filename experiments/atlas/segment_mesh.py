"""Transfer the landing objective to point clouds without trajectory information."""
import math
import sys

import torch

from direction_mesh import main
from observed_step import variants
from segment_calibrate import attach,fit


@torch.no_grad()
def mesh(net,x,normal=False):
    ref = variants(net,x)[0]['raw_safe'].double()
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    # Single-frame sequences yield only shared observations, never interpolated ties.
    models,rows = dict(base=ref),[]
    for tag in (('normal',) if normal else ('static','seam')):
        d = None
        if normal:
            from verify import encode
            d = ref.moe.experts[0].encoder(encode(ref,x[:2].double())).size(1)
        params,row = fit(ref,ref,[x.double()[:,None]],unit,refresh=tag!='static',d=d)
        if row['ties']:
            raise ValueError('Unexpected temporal information in an unordered cloud.')
        models[tag] = attach(ref,ref,params)
        rows.append(dict(tag=tag,**row))
    return {k:m.float() for k,m in models.items()},rows


if __name__=='__main__':
    normal = '--normal' in sys.argv
    if normal:
        sys.argv.remove('--normal')
    main(lambda net,x:mesh(net,x,normal),moving=True)
