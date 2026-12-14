"""Test coordinate return with fixed trajectory models. No re-routing inside a chart."""
import torch

import gate_direction_double
from pilot import OUT
from report import table
from return_frame import attach
from scale_eval import options,run
import spatial_audit
import spatial_fit


@torch.no_grad()
def compare(cfg,models,x):
    parents = spatial_fit.prepare(cfg,models,x)
    variants,records = {},[]
    for parent in ('base','local'):
        for steps in (0,1,2):
            tag = parent if not steps else f'{parent}_{steps}'
            variants[tag],log = attach(parents[parent],x,steps)
            records.extend(dict(tag=tag,**r) for r in log)
    return variants,records


def main(compare,*,extra=()):
    cfg = options(spatial=True,audit=True)
    if cfg.explain or (cfg.check and (cfg.sample or cfg.fresh)):
        raise ValueError('Run independent diagnostics, generation and held-out scores separately.')

    def prepare(cfg,models,x):
        return compare(cfg,models,x)[0]

    if cfg.check=='double':
        gate_direction_double.main(cfg,prepare,extra=extra)
    elif cfg.check in ('training','overlap'):
        cfg.fresh = cfg.check=='overlap'
        log = []
        def record(cfg,models,x):
            variants,records = compare(cfg,models,x)
            log.extend(records)
            return variants
        spatial_audit.main(cfg,record,scan=False)
        if not cfg.fresh:
            table(OUT/cfg.tag/'fit.csv',log)
    else:
        run(cfg,prepare)


if __name__=='__main__':
    main(compare)
