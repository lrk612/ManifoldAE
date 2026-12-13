"""Paired decoder residual fits after the screened coordinate update."""
import torch

import step_eval
import step_probe
from chart_step import variants
from lift_model import fit


@torch.no_grad()
def build(net,x):
    previous,_ = variants(net,x)
    return fit(previous['safe'],x)


if __name__=='__main__':
    cfg = step_eval.arguments()
    step_eval.run(cfg,build)
    if not cfg.sample:
        step_probe.run(cfg,build)
