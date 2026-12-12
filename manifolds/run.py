"""Train a denoiser and local experts, then evaluate unconditional generation."""

import torch

from core import phase1, phase2
from core.run import parse_args, fit_or_load, check_backbone
from core.model import BottleneckNet, MoE_BottleneckNet
from .datasets import ManifoldDataset
from .lorenz import LorenzDataset


# 每项给出专家维度、Phase 1 轮数、Phase 2 轮数。
SYSTEMS = {
    'circle': (1, 5000, 1000),
    'spiral': (1, 5000, 1000),
    'trefoil': (1, 1000, 1000),
    'sphere': (2, 5000, 1000),
    'torus': (2, 5000, 1000),
    'mobius': (2, 5000, 1000),
    'klein': (2, 5000, 1000),
    'swiss': (2, 5000, 1000),
    's_curve': (2, 5000, 1000),
    'lorenz': (2, 1000, 1000),
}
SAMPLES = 5000
EVAL_SEED = 20261129


def leading_std(points):
    centered = points - points.mean(dim=0)
    _, s, _ = torch.linalg.svd(centered, full_matrices=False)
    return (s[0].square() / (len(points) - 1)).sqrt()


def prepare(system, seed):
    dataset = (LorenzDataset(seed) if system == "lorenz" else
               ManifoldDataset(system, n_steps=SAMPLES, high_dim=64, seed=seed, noise=0.))
    # Use separate data draws for the two spectral diagnostics and the training set.
    t_speciation = (1 / (1 + leading_std(dataset.get_full_data()[0]))).item()
    obs, _, native = dataset.get_full_data()
    dimension = getattr(dataset, "intrinsic_dim", native.shape[1])
    ratio = len(obs) ** (1 / dimension) / leading_std(obs).item()
    t_collapse = ratio / (1 + ratio)
    high, _, low = dataset.get_full_data()
    return dataset, high[:SAMPLES], low[:SAMPLES], t_speciation, t_collapse


def main():
    args = parse_args(__doc__, SYSTEMS)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    dataset, high, low, ts, tc = prepare(args.system, args.seed)
    d = args.dimension
    folder = args.log_root / args.system / "x64_z64" / f"seed{args.seed}"
    print(f"{args.system} K{2*d}D{d} seed={args.seed} snapshots={len(high)} "
          f"epochs={args.phase1_epochs}+{args.phase2_epochs} t_speciation={ts:.8g}", flush=True)
    base = BottleneckNet(64, 64).to(args.device)

    def fit_phase1():
        return phase1.train(high, base, n_epochs=args.phase1_epochs, batch_size=256, lr=1e-3)

    fit_or_load(base, folder, fit_phase1 if args.stage in ("all", "phase1") else None, ("v-loss",))
    if args.stage == "phase1":
        return
    # Start Phase 2 from the same seed in joint and separate CLI invocations.
    torch.manual_seed(args.seed)
    model = MoE_BottleneckNet(64, 64, intrinsic_dim=d, n_experts=2*d).to(args.device)
    model.autoencoder.load_state_dict(base.state_dict())

    def fit_phase2():
        return phase2.train(high, model, n_epochs=args.phase2_epochs, batch_size=256,
                            lr=1e-3, t_speciation=ts)

    fit_or_load(model, folder / "MoE", fit_phase2 if args.stage in ("all", "phase2") else None,
                ("Diffusion", "Balance", "Sharpness"))
    check_backbone(base, model)
    if args.stage in ("all", "test"):
        from .evaluate import evaluate
        noise = torch.randn((SAMPLES, 64), generator=torch.Generator().manual_seed(EVAL_SEED))
        evaluate(folder, dataset, high, low, base.eval(), model.eval(), noise.to(args.device), ts, tc)


if __name__ == "__main__":
    main()
