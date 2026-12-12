"""单帧无条件生成：先训练去噪器测维，再训练局部专家。"""

import torch

from core import phase1, phase2
from core.model import BottleneckNet, MoE_BottleneckNet
from core.run import check_backbone, fit_or_load, parse_args
from .data import load_data
from .dimension import estimate


# 专家维度由 Phase 1 测量。每轮遍历全部有效训练帧。
SYSTEMS = {name: (None, 1000, 1000) for name in ('weather', 'electricity', 'traffic')}


def trained_dimension(folder):
    # 跨设备重算谱隙可能改变 d，单独测试时沿用训练目录中的配置。
    paths = list(folder.glob('K*D*/MoE/model.pth'))
    if not paths:
        raise FileNotFoundError(f'Train Phase 2 first: {folder}')
    if len(paths) > 1:
        raise ValueError(f'Multiple Phase 2 configurations in {folder}')
    config = paths[0].parents[1].name
    d = int(config.split('D')[-1])
    if config != f'K{2*d}D{d}':
        raise ValueError(f'Unexpected expert configuration: {config}')
    return d


def main():
    args = parse_args(__doc__, SYSTEMS, log_subdir='timeseries_1000')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    train, valid, test, times = load_data(args.system, return_times=True)
    points = torch.from_numpy(train)
    width = points.shape[1]
    folder = args.log_root / args.system / f'x{width}_z64' / f'seed{args.seed}'
    print(f'{args.system} train={train.shape} valid={valid.shape} test={test.shape} '
          f'seed={args.seed} epochs={args.phase1_epochs}+{args.phase2_epochs}', flush=True)
    base = BottleneckNet(width).to(args.device)

    def fit_phase1():
        return phase1.train(points, base, n_epochs=args.phase1_epochs, batch_size=256)

    fit_or_load(base, folder, fit_phase1 if args.stage in ('all', 'phase1') else None, ('v-loss',))
    base.eval()
    d = trained_dimension(folder) if args.stage == 'test' else estimate(base, points, folder)
    if args.stage == 'phase1':
        return

    # 单帧各通道已按训练集标准化，协方差用来确定切换时间和绘图坐标。
    eigenvalues, vectors = torch.linalg.eigh(points.T @ points / (len(points) - 1))
    axes = vectors[:, -2:].flip(1)
    ts = 1 / (1 + eigenvalues[-1].sqrt().item())
    torch.manual_seed(args.seed)
    model = MoE_BottleneckNet(width, intrinsic_dim=d, n_experts=2*d).to(args.device)
    model.autoencoder.load_state_dict(base.state_dict())
    output = folder / f'K{2*d}D{d}'
    print(f'K={2*d} d={d} t_speciation={ts:.8g}', flush=True)

    def fit_phase2():
        return phase2.train(points, model, n_epochs=args.phase2_epochs, batch_size=256,
                            t_speciation=ts, cuda_graph=True)

    fit_or_load(model, output / 'MoE', fit_phase2 if args.stage in ('all', 'phase2') else None,
                ('Diffusion', 'Balance', 'Sharpness'))
    check_backbone(base, model)
    if args.stage in ('all', 'test'):
        from .evaluate import evaluate
        evaluate(args.system, torch.from_numpy(test).to(args.device), times, base, model.eval(),
                 ts, axes, folder, output)


if __name__ == '__main__':
    main()
