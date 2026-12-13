"""各类数据共用的命令行、阶段权重和训练曲线。"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch


def parse_args(description, systems, log_subdir=''):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('system', choices=systems)
    parser.add_argument('--stage', choices=('all', 'phase1', 'phase2', 'test', 'test-master'),
                        default='all', help='test-master 只读 master 权重，输出到 master_eval/')
    parser.add_argument('--phase1-epochs', type=int)
    parser.add_argument('--phase2-epochs', type=int)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--device', default='cuda:0' if torch.cuda.is_available() else 'cpu')
    root = Path(__file__).resolve().parents[1] / 'log' / log_subdir
    parser.add_argument('--log-root', type=Path, default=root)
    args = parser.parse_args()
    args.dimension, phase1_epochs, phase2_epochs = systems[args.system]
    if args.phase1_epochs is None:
        args.phase1_epochs = phase1_epochs
    if args.phase2_epochs is None:
        args.phase2_epochs = phase2_epochs
    if min(args.phase1_epochs, args.phase2_epochs) < 1:
        parser.error('Epoch counts must be positive.')
    return args


def phase2_paths(base, stage):
    """返回 MoE 权重的根目录和评测目录，不覆盖 master 或报告 1 的结果。"""
    if stage == 'test-master':
        return base, base / 'master_eval'
    return base / 'merged', base / 'merged'


def save_state(path, state):
    # 中断时只留下临时文件，完整权重才用于下次加载。
    pending = path.with_suffix('.tmp')
    torch.save(state, pending)
    pending.replace(path)


def fit_or_load(model, folder, fit, labels):
    path = folder / 'model.pth'
    if path.is_file():
        device = next(model.parameters()).device
        model.load_state_dict(torch.load(path, map_location=device, weights_only=True))
        print(f'Loaded {path}', flush=True)
        return
    if fit is None:
        raise FileNotFoundError(f'Train the required stage first: {path}')
    folder.mkdir(exist_ok=True, parents=True)
    values = np.asarray(fit()).reshape(-1, len(labels))
    if not np.isfinite(values).all():
        raise RuntimeError('Nonfinite training loss')
    fig, ax = plt.subplots(figsize=(6, 4))
    for name, series in zip(labels, values.T):
        ax.plot(np.arange(1, len(series) + 1), series, label=name)
    ax.set(xlabel='Epoch', ylabel='Loss', yscale='log' if len(labels) == 1 else 'symlog')
    ax.legend(frameon=False)
    fig.savefig(folder / 'loss.png', dpi=180, bbox_inches='tight')
    plt.close(fig)
    save_state(path, model.state_dict())
    print(f'Saved {path}', flush=True)


def check_backbone(base, mixture):
    """拒绝把来自不同实验的 Phase 1 和 Phase 2 权重混在一起评估。"""
    embedded = mixture.autoencoder.state_dict()
    if any(not torch.equal(value, embedded[name]) for name, value in base.state_dict().items()):
        raise ValueError('The Phase 2 checkpoint and Phase 1 model do not match.')
