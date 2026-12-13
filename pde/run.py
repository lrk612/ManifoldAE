"""Train the diffusion and MoE models on native PDE fields."""

import torch

from core.run import parse_args, fit_or_load, save_state, check_backbone, phase2_paths
from core.model import BottleneckNet, MoE_BottleneckNet
from core.phase1 import train as train_diffusion
from core.phase2 import LOSS_LABELS, train as train_moe
from data.pde import load_data
from .conv_backbone import SpatialBottleneckNet, SpatialMoEBottleneckNet


# 每项给出专家维度、Phase 1 轮数、Phase 2 轮数。
SYSTEMS = {
    'lo': (1, 2000, 2000),
    'ks': (2, 2000, 2000),
    'fhn_stable': (1, 2000, 2000),
    'cylinder': (1, 2000, 2000),
}
HIDDEN = 64


@torch.no_grad()
def eigen_axes(train):
    # 协方差的最大特征值确定 MoE 起始时间，前两个主方向用于画 gate。
    _, singular, vectors = torch.pca_lowrank(train, q=3, center=True, niter=5)
    top_eigenvalue = singular[0].square() / (len(train) - 1)
    return (1 / (1 + top_eigenvalue.sqrt())).item(), vectors[:, :2]


def main():
    args = parse_args(__doc__, SYSTEMS)
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    if device.type == 'cuda':
        torch.backends.cudnn.benchmark = True
    data = load_data(args.system)
    print(f"Data: {data['source']}, split ranges: {data['split_ranges']}", flush=True)
    raw = data.pop('diffusion_train').to(device)
    features = raw.shape[-1]
    dimension = args.dimension
    experts = dimension * 2
    base = args.log_root / args.system / f'x{features}_z{HIDDEN}' / f'seed{args.seed}'
    weights, run = phase2_paths(base, args.stage)
    config = f'K{experts}D{dimension}'
    base.mkdir(parents=True, exist_ok=True)

    # 仅使用训练帧估计均值与尺度。
    center = raw.mean(dim=0)
    scale = (raw - center).square().mean().sqrt().clamp_min(1e-8)
    normalization = base / 'normalization.pth'
    if normalization.exists():
        state = torch.load(normalization, map_location=device, weights_only=True)
        if not (torch.allclose(center, state['center'], atol=1e-6)
                and torch.allclose(scale, state['scale'], atol=1e-6)):
            raise ValueError('Training data changed. Use a separate run directory.')
        center, scale = state['center'], state['scale']
    elif args.stage in ('all', 'phase1'):
        save_state(normalization, {'center': center.cpu(), 'scale': scale.cpu()})
    else:
        raise FileNotFoundError(f'Missing training statistics: {normalization}')
    training = (raw - center) / scale
    del raw
    ts, axes = eigen_axes(training)
    print(f'PDE_CONFIG\t{args.system}\t{features}\t{dimension}\t{experts}\t{data["dt"]}\t'
          f'{len(training)}\t{args.phase1_epochs}\t{args.phase2_epochs}\t{ts:.7g}\t{scale.item():.7g}',
          flush=True)

    if args.system == 'ks':
        batch = 256
        phase1 = BottleneckNet(features, HIDDEN).to(device)
        phase2 = MoE_BottleneckNet(features, HIDDEN, intrinsic_dim=dimension, n_experts=experts).to(device)
    else:
        batch = 128
        shape = data['field_shape']
        phase1 = SpatialBottleneckNet(shape, HIDDEN).to(device, memory_format=torch.channels_last)
        phase2 = SpatialMoEBottleneckNet(shape, HIDDEN, dimension, experts).to(
            device, memory_format=torch.channels_last)

    def fit_phase1():
        history = train_diffusion(training, phase1, n_epochs=args.phase1_epochs, batch_size=batch, lr=1e-3)
        # 单独跑 Phase 2 时，也从同一随机数状态开始打乱数据和加噪。
        rng = {'cpu': torch.get_rng_state()}
        if device.type == 'cuda':
            rng['cuda'] = torch.cuda.get_rng_state(device)
        save_state(base / 'phase2_rng.pth', rng)
        return history

    def fit_phase2():
        rng = torch.load(base / 'phase2_rng.pth', map_location='cpu', weights_only=True)
        torch.set_rng_state(rng['cpu'])
        if device.type == 'cuda' and 'cuda' in rng:
            torch.cuda.set_rng_state(rng['cuda'], device)
        return train_moe(training, phase2, n_epochs=args.phase2_epochs, batch_size=batch,
                         lr=1e-3, t_speciation=ts)

    print('Phase 1', flush=True)
    fit_or_load(phase1, base, fit_phase1 if args.stage in ('all', 'phase1') else None, ('v-loss',))
    if args.stage == 'phase1':
        return
    print('Phase 2', flush=True)
    phase2.autoencoder.load_state_dict(phase1.state_dict())
    fit_or_load(phase2, weights / config / 'MoE', fit_phase2 if args.stage in ('all', 'phase2') else None,
                LOSS_LABELS)
    check_backbone(phase1, phase2)
    if args.stage in ('all', 'test', 'test-master'):
        from .evaluate import evaluate
        evaluate(args.system, data, phase1.eval(), phase2.eval(), center, scale, ts, axes, run, run / config)


if __name__ == '__main__':
    main()
