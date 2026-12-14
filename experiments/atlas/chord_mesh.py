"""Check the chart-wide chord rule without temporal links or true tangents in fitting."""
import torch

from chart_conditional import penalty
from chart_tracks import variants
from chord_frame import adapt
from direction_mesh import main
from observed_step import variants as observed


def prepare(net,x):
    ref = observed(net,x)[0]['raw_safe']
    smooth,steps = adapt(ref,x)
    idx = torch.arange(len(x),device=x.device)
    pool = x,idx,idx.new_empty(0,2)
    fitted,log = variants(smooth,x,pool,penalty=penalty,tags=('noise_cov',))
    for step,r in zip(steps,log):
        step.update(fraction=r['alpha'],centers=r['centers'])
    return dict(base=ref,chord=smooth,chord_cov=fitted['noise_cov']),steps


if __name__=='__main__':
    main(prepare)
