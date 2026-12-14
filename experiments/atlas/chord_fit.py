"""Evaluate the coordinate chord rule with and without a new inverse fit."""
from pilot import OUT
from chart_tracks import training,variants
from chord_frame import adapt,precise_frame
from report import table
from scale_eval import options,run
from scale_jet import terms


def prepare(cfg,models,x):
    # 'base' is always the frozen raw_safe model from the paired evaluation.
    ref = models['base']
    net,step = adapt(ref,x)
    data = training(cfg,x)
    fit,log = variants(net,x,data,penalty=terms(net,data),tags=('noise_cov','tangent'))
    if not cfg.sample and not cfg.fresh:
        folder = OUT/cfg.tag
        table(folder.with_name(folder.name+'_step.csv'),step)
        table(folder.with_name(folder.name+'_fit.csv'),log)
    if cfg.precise:
        for m in fit.values():
            precise_frame(m)
    return dict(base=ref,chord=net,chord_cov=fit['noise_cov'],chord_c1=fit['tangent'])


if __name__=='__main__':
    run(options(chord=True),prepare)
