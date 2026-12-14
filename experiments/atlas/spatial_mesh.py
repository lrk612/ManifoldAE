"""Fit on training observations before the analytic parameterization is loaded."""
import torch

from chart_conditional import penalty
from chart_tracks import variants
from direction_mesh import main
from observed_step import variants as observed
from spatial_fit import fit,install


def prepare(net,x,*,iterations=160):
    ref = observed(net,x)[0]['raw_safe']
    idx = torch.arange(len(x),device=x.device)
    pool = x,idx,idx.new_empty(0,2)
    models,_ = variants(ref,x,pool,penalty=penalty,tags=('noise_cov',))
    full = models['noise_cov']
    weights,records = fit(ref,full,x,iterations=iterations)
    return dict(base=ref,noise_cov=full,**install(full,weights)),records


if __name__=='__main__':
    main(prepare)
