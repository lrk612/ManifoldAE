"""单帧无条件生成。用训练集近邻 MLE 确定专家维度。"""

import torch

from core import phase1, phase2
from core.model import BottleneckNet, MoE_BottleneckNet
from core.run import check_backbone, fit_or_load, parse_args
from .data import load_data
from .dimension import estimate


# 训练集 pooled MLE 四舍五入得到 d。训练和测试都使用同一组固定配置。
# 每项为专家维度、Phase 1 轮数、Phase 2 轮数。
SYSTEMS = {
    'weather': (3, 1000, 1000),
    'electricity': (8, 1000, 1000),
    'traffic': (9, 1000, 1000),
}


def main():
    args = parse_args(__doc__, SYSTEMS, log_subdir='timeseries_mle')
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
    d = args.dimension
    if args.stage in ('phase1', 'all'):
        measured = estimate(base, points, folder)
        if measured != d:
            print(f'Rounded MLE is {measured}. Using configured d={d}.', flush=True)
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
