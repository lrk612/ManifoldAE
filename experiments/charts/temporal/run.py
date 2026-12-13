"""单专家与多专家的配对实验，逐系统运行。

python experiments/charts/temporal/run.py etth1 --warmup
python experiments/charts/temporal/run.py etth2 --archive DIR --warmup
不带 --archive 时使用正式的 11 个数据集。外部数据格式见 archives.py。
默认读取 log/timeseries，可用 --log-root 指到相同布局的权重目录。
如无对应权重，缺失的阶段会在 out/ 内训练。--warmup 增加三次初始化对照。
"""

import argparse
import copy
import csv
from pathlib import Path
import sys

import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))
from core.model import BottleneckNet, MoE_BottleneckNet
from core.run import check_backbone, save_state
from timeseries.data import GROUP
from timeseries.dimension import geometry
from timeseries.series import load_data
from timeseries.temporal import TemporalNet
from timeseries.train import PHASE1_EPOCHS, PHASE2_EPOCHS, fit
from evaluation import compare, routing

ETT = ('etth1', 'etth2', 'ettm2')


def build(base, width, d, mode, seed):
    # 只改变初始化。单专家概率恒为 1，门控不参与训练。
    torch.manual_seed(seed)
    single = mode in ('K1', 'Wide')
    model = MoE_BottleneckNet(width, intrinsic_dim=d, n_experts=1 if single else 2 * d)
    if mode == 'Wide':
        control = MoE_BottleneckNet(width, intrinsic_dim=d, n_experts=2 * d)
        target = sum(p.numel() for p in control.moe.parameters())
        hidden = round((target - 64 - d) / (130 + 2 * d))
        expert = model.moe.experts[0]
        torch.manual_seed(seed)
        expert.encoder = nn.Sequential(nn.Linear(64, hidden), nn.ReLU(), nn.Linear(hidden, d))
        expert.decoder = nn.Sequential(nn.Linear(d, hidden), nn.ReLU(), nn.Linear(hidden, 64))
    if single:
        model.moe.gate.requires_grad_(False)
    model.autoencoder = copy.deepcopy(base)
    return model.to(next(base.parameters()).device)


def load_or_fit(ds, model, out, ref=None, ts=None, warm=0):
    # 复用正式权重时只读，当前目录仅缓存新训练的权重。
    path = ref if ref is not None and ref.is_file() else out
    if path.exists():
        model.load_state_dict(torch.load(path, map_location=ds.device, weights_only=True))
    else:
        torch.manual_seed(1)
        epochs = PHASE1_EPOCHS if ts is None else PHASE2_EPOCHS
        fit(ds, model, epochs, 1, ts, gate_warmup=warm)
        save_state(path, model.state_dict())
    return model.eval()


def write(path, rows):
    with path.open('w', encoding='utf-8', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    with (HERE / 'datasets.csv').open(encoding='utf-8') as f:
        groups = {row['key']: row['group'] for row in csv.DictReader(f)}
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset', choices=groups)
    parser.add_argument('--archive', type=Path, help='预处理数据根目录，见 archives.py')
    parser.add_argument('--log-root', type=Path)
    parser.add_argument('--warmup', action='store_true', help='ETT 的四种模型，各三个初始化')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    name = args.dataset
    if args.warmup and name not in ETT:
        parser.error('--warmup requires etth1, etth2 or ettm2')
    torch.set_num_threads(1)
    device = torch.device(args.device)
    if device.type == 'cuda':
        torch.cuda.set_device(device.index or 0)
    if args.archive:
        from archives import load_archive

        ds = load_archive(args.archive, name, groups[name], device)
        logs = args.log_root or args.archive / 'log'
    elif name in GROUP:
        ds = load_data(name, device)
        logs = args.log_root or ROOT / 'log/timeseries'
    else:
        parser.error(f'{name} requires prepared data under --archive DIR')

    out = HERE / 'out' / name
    out.mkdir(parents=True, exist_ok=True)
    ref = logs / groups[name] / name / f'x{ds.width}_z64' / 'seed1'
    d, ts, *_ = geometry(ds, out)
    torch.manual_seed(1)
    net = TemporalNet(ds.C) if groups[name] == 'cnn' else BottleneckNet(ds.width)
    base = load_or_fit(ds, net.to(device), out / 'base.pth', ref / 'model.pth')
    scores, controls = [], []
    modes = ('K1', 'Wide', 'orig', 'warm') if args.warmup else ('K1', 'orig')
    for seed in (1, 2, 3) if args.warmup else (1,):
        for mode in modes:
            original = ref / f'K{2*d}D{d}' / 'MoE/model.pth' if (mode, seed) == ('orig', 1) else None
            model = build(base, ds.width, d, mode, seed)
            load_or_fit(
                ds, model, out / f'{mode}_{seed}.pth', original, ts, 100 if mode == 'warm' else 0
            )
            check_backbone(base, model)
            metric = compare(ds, base, model, ts)
            row = dict(
                dataset=name, seed=seed, mode=mode, d=d, n=len(ds.test), test_share=metric['share']
            )
            for key in ('w1', 'end', 'full'):
                for label, value in zip(('base', 'soft', 'hard'), metric[key]):
                    row[f'{key}_{label}'] = value
            if args.warmup and mode in ('orig', 'warm'):
                check = routing(ds, model)
                assert abs(check['hard'] - row['end_hard']) < 1e-5
                controls.append(dict(dataset=name, seed=seed, mode=mode, **check))
            scores.append(row)
            print('SCORE', row, flush=True)
    write(out / 'scores.csv', scores)
    if controls:
        write(out / 'routing.csv', controls)


if __name__ == '__main__':
    main()
