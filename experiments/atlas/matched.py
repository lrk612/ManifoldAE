"""Control: v7 Phase 2 with K=4d, sampled at two budgets in one Adam run."""
import torch
from torch.optim.optimizer import register_optimizer_step_post_hook

from pilot import OUT, ROOT, SYSTEMS, prepare
from core import phase2
from core.model import MoE_BottleneckNet
from core.run import save_state


def train(name):
    d = SYSTEMS[name][0]
    _, high, _, ts, _ = prepare(name, 1)
    path = ROOT/'log'/name/'x64_z64'/'seed1'/'model.pth'
    torch.manual_seed(1)
    net = MoE_BottleneckNet(64, intrinsic_dim=d, n_experts=4*d).cuda()
    net.autoencoder.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))
    steps = 0

    # Take the intermediate snapshot after the update without resetting Adam or the RNG.
    def snapshot(optimizer, args, kwargs):
        nonlocal steps
        steps += 1
        if steps not in (6000, 20000):
            return
        tag = 'v7short' if steps == 6000 else 'v7wide'
        dest = OUT/tag/f'{name}.pth'
        dest.parent.mkdir(exist_ok=True, parents=True)
        config = dict(seed=1, beta=0., steps=steps, epochs=steps//20, K=4*d, d=d)
        save_state(dest, dict(model=net.state_dict(), args=config))
        print('Saved', dest, config, flush=True)

    assert (len(high)+255)//256 == 20
    print('Training', name, 'K', 4*d, 'd', d, flush=True)
    with register_optimizer_step_post_hook(snapshot):
        phase2.train(high, net, n_epochs=1000, batch_size=256, lr=1e-3,
                     t_speciation=ts, cuda_graph=True)
    assert steps == 20000


if __name__ == '__main__':
    torch.set_num_threads(2)
    for system in ('torus', 'klein', 'mobius', 'circle', 'sphere'):
        train(system)
