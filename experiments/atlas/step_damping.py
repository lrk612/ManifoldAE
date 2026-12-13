"""Smoothly temper the step at points far from the decoded chart."""
import copy

import torch

from chart_step import Updated,select
import step_eval
import step_probe


@torch.no_grad()
def variants(net,x):
    ref = Updated(copy.deepcopy(net),x).eval().requires_grad_(False)
    models = {'base':net}
    rows = []
    for key in ('before','after'):
        model = copy.deepcopy(ref)
        for e in model.moe.experts:
            e.encoder.policy = key
        log = select(model,x)
        for e,row in zip(model.moe.experts,log):
            e.encoder.strength = row['alpha']
            rows.append(dict(tag=key,**row))
        models[key] = model
    return models,rows


if __name__=='__main__':
    cfg = step_eval.arguments()
    step_eval.run(cfg,variants)
    if not cfg.sample:
        step_probe.run(cfg,variants)
