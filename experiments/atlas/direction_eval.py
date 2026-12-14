"""Perturbations, interpolated ties or paired generation for the directional loss."""
import chart_draws
import chart_noise
from chart_direction import candidates
from step_eval import arguments


def observed(cfg,net,x):
    from observed_step import variants
    return variants(net,x)[0]


if __name__=='__main__':
    cfg = arguments(observed=True)
    builder = observed if cfg.observed else candidates
    if cfg.sample:
        cfg.sample = False
        chart_draws.run(cfg,builder)
    else:
        chart_noise.run(cfg,builder)
