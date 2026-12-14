"""Contrast span-wise inverse fitting with matching the previous decoder derivative."""
from chart_guard import build
import step_eval
import step_probe


def variants(net,x):
    return build(net,x,{'drift':(.1,'drift'),'span':(.1,'inverse'),'weak':(.025,'inverse')})


if __name__=='__main__':
    cfg = step_eval.arguments()
    step_eval.run(cfg,variants)
    if not cfg.sample:
        step_probe.run(cfg,variants)
