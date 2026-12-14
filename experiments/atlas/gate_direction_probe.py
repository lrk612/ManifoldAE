"""Measure directed changes of domain on the same held-out cohorts."""
from gate_direction import prepare
from scale_eval import options
from spatial_audit import main


if __name__=='__main__':
    cfg = options(spatial=True)
    cfg.fresh = True
    main(cfg,prepare,scan=False)
