"""时间序列无条件生成。python -m timeseries.run <系统名> [--stage test]。"""

import copy

import torch

from core.model import BottleneckNet, MoE_BottleneckNet
from core.phase2 import LOSS_LABELS
from core.run import check_backbone, fit_or_load, parse_args, phase2_paths
from .data import GROUP
from .dimension import geometry, plot_spectrum
from .series import load_data
from .temporal import TemporalNet
from .train import BATCH, PHASE1_EPOCHS, PHASE2_EPOCHS, STEPS, fit

# 本征维度由训练样本的 MLE 决定，两个阶段使用统一的训练预算。
SYSTEMS = {name: (None, PHASE1_EPOCHS, PHASE2_EPOCHS) for name in GROUP}


def main():
    args = parse_args(__doc__, SYSTEMS, log_subdir='timeseries')
    torch.set_num_threads(2)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index or 0)
    name, group = args.system, GROUP[args.system]
    print('CONFIG', name, group, args.phase1_epochs, args.phase2_epochs, STEPS, BATCH, flush=True)
    ds = load_data(name, device)
    print('DATA', name, group, 'TNC', (ds.T, ds.N, ds.C), 'M', ds.M, 'counts',
          len(ds.train), len(ds.val), len(ds.test), flush=True)
    folder = args.log_root / group / name / f'x{ds.width}_z64' / f'seed{args.seed}'
    weights, run = phase2_paths(folder, args.stage)
    run.mkdir(exist_ok=True, parents=True)
    d, ts, mean, axes, sample = geometry(ds, run)
    print(f'GEOM {name} d={d} K={2*d} width={ds.width} ts={ts:.6f}', flush=True)

    torch.manual_seed(args.seed)
    base = (TemporalNet(ds.C) if group == 'cnn' else BottleneckNet(ds.width)).to(device)

    def phase1():
        return fit(ds, base, args.phase1_epochs, args.seed)

    fit_or_load(base, folder, phase1 if args.stage in ('all', 'phase1') else None, ('v-loss',))
    base.eval()
    if args.stage in ('phase1', 'all'):
        plot_spectrum(base, sample, run)
    if args.stage == 'phase1':
        return

    torch.manual_seed(args.seed)
    model = MoE_BottleneckNet(ds.width, intrinsic_dim=d, n_experts=2*d)
    model.autoencoder = copy.deepcopy(base)
    model.to(device)
    config = f'K{2*d}D{d}'

    def phase2():
        return fit(ds, model, args.phase2_epochs, args.seed, ts)

    fit_or_load(model, weights / config / 'MoE', phase2 if args.stage in ('all', 'phase2') else None,
                LOSS_LABELS)
    check_backbone(base, model)
    if args.stage in ('test', 'test-master', 'all'):
        from .evaluate import evaluate
        evaluate(ds, base, model.eval(), ts, mean, axes, run, run / config)
    print('FINISHED', name, flush=True)


if __name__ == '__main__':
    main()
