"""Fit conditional inverse slopes after refining the encoder, with raw_safe as control."""
import argparse

import chart_draws
import chart_noise
import chart_tracks
import observed_step
import step_eval
import step_probe
from chart_conditional import penalty,TAGS


def fit(cfg,net,x):
    # The coordinate step always uses the original decoder. Only the final
    # inverse gets a new residual, so the coordinates are fixed across fits.
    model = observed_step.variants(net,x)[0]['raw_safe']
    return chart_tracks.variants(model,x,chart_tracks.training(cfg,x),penalty=penalty,tags=TAGS)


def models(cfg,net,x):
    return fit(cfg,net,x)[0]


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('mode',choices=('scores','noise','draws'))
    cfg = step_eval.arguments(parser=p)
    if cfg.mode=='scores':
        build = lambda net,x:fit(cfg,net,x)
        step_eval.run(cfg,build)
        if not cfg.sample:
            step_probe.run(cfg,build)
    elif cfg.mode=='noise':
        chart_noise.run(cfg,models)
    else:
        chart_draws.run(cfg,models)
