"""Fixed-coordinate transfer checks for chart-wise residual regression."""
from chart_regression import build
import step_eval
import step_probe


if __name__=='__main__':
    cfg = step_eval.arguments()
    step_eval.run(cfg,build)
    if not cfg.sample:
        step_probe.run(cfg,build)
