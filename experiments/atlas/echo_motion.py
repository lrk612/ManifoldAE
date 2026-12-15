"""Does denoising suppress spurious motion *in local coordinates*? Evaluation only."""

import torch

from basin_eval import arguments,key,model
from basin_normal import topology,frame
from echo_eval import install
from echo_head import restore
from echo_probe import OUT,source,digest,table
from verify import encode


def displacement(j,delta,expected):
    """Pull a code change back to the clean point's orthonormal tangent frame."""
    if j.shape[1]!=j.shape[2] or len(j)!=len(delta) or delta.shape!=expected.shape:
        raise ValueError('Expected square intrinsic derivatives and paired displacements')
    sigma = torch.linalg.svdvals(j)
    if not torch.isfinite(sigma).all() or (sigma[:,-1]<=1.e-10).any():
        raise ValueError('Degenerate evaluation point, cannot interpret code drift')
    step = torch.linalg.solve(j,delta.unsqueeze(-1)).squeeze(-1)
    return (step-expected).norm(dim=-1),float(sigma[:,-1].min())


def codes(net,x,owner):
    h = encode(net,x)
    idx = torch.arange(len(x))
    return torch.stack([m.encoder(h) for m in net.moe.experts],1)[idx,owner]


def jacobian(net,x,basis,owner):
    parts = []
    for b in basis.unbind(2):
        _,dz = torch.func.jvp(lambda p:codes(net,p,owner),(x,),(b.contiguous(),))
        parts.append(dz)
    return torch.stack(parts,dim=-1)


def points(name):
    native,basis = topology._mesh(name,4096 if name=='circle' else 64)[:2]
    mat = topology.ManifoldDataset(name,high_dim=64,seed=1).projection_matrix
    lift = torch.from_numpy(mat).double()
    x = torch.from_numpy(native)@lift.T
    d,q = basis.shape[-1],lift.size(1)
    axes = frame(lift,torch.from_numpy(basis))
    tangent = axes[:,:,:d]
    rng = torch.Generator().manual_seed(451193)
    # Unit-length directions within each subspace. Identical magnitudes and
    # seeds for tangent, native normal, and normal outside the linear lift.
    noise = {}
    for k,group in [('tangent',tangent),('native',axes[:,:,d:q]),('outside',axes[:,:,q:])]:
        w = torch.randn((len(x),group.shape[2]),generator=rng,dtype=x.dtype)
        noise[k] = .01*(group@torch.nn.functional.normalize(w).unsqueeze(-1)).squeeze(-1)
    # Same clock and standard deviation as one diffusion training observation.
    noise['ambient'] = torch.randn(x.shape,generator=rng,dtype=x.dtype)/99
    return x,tangent,noise


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    if data_seed!=1 or name=='lorenz':
        raise ValueError('Analytic mesh with projection 1 only')
    stem = key(name,data_seed,seed,mode,trial)
    folder = OUT/tag/stem
    folder.mkdir(parents=True,exist_ok=False)
    ds = source(name,data_seed)
    path = OUT/'echoDense'/stem
    net = restore(path,name,'buffer') if path.is_dir() else model(OUT/'basinFit'/stem,name).double()
    install(net,ds.high.contiguous().double(),'metric')
    x,b,steps = points(name)
    def winner(p):
        return net.moe.gate(encode(net,p)).argmax(-1)
    owner = winner(x)
    z = codes(net,x,owner)
    j = jacobian(net,x,b,owner)
    clean = []
    for e in net.moe.experts:
        clean.append(net.autoencoder.decode(e(encode(net,x))[0]))
    idx = torch.arange(len(x))
    y = torch.stack(clean,1)[idx,owner]
    records = []
    for label,step in steps.items():
        q = x+step
        # True tangent projection is used here only to evaluate the learned coordinates.
        expected = (b.mT@step.unsqueeze(-1)).squeeze(-1)
        noisy = winner(q)
        h = encode(net,q)
        fixed = codes(net,q,owner)
        moved = torch.stack([net.autoencoder.decode(e(h)[0]) for e in net.moe.experts],1)[idx,noisy]
        diff,minimum = displacement(j,fixed-z,expected)
        clean_err = (y-x).norm(dim=1)
        # Deviation from first-order tangential motion, with natural rerouting.
        jump = (moved-y-(b@expected.unsqueeze(-1)).squeeze(-1)).norm(dim=1)
        def rms(u):
            return float(u.square().mean().sqrt())
        records.append(dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                stem=stem,n=len(x),direction=label,draw=451193,observations=digest(x),noise=digest(step),
                basis=digest(b),owners=digest(owner),changed=int((noisy!=owner).sum()),
                input_rms=rms(step.norm(dim=1)),sigma_min=minimum,drift=rms(diff),
                drift_p95=float(diff.quantile(.95)),drift_max=float(diff.max()),
                jump=rms(jump),jump_p95=float(jump.quantile(.95)),jump_max=float(jump.max()),
                clean_error=rms(clean_err),noisy_error=rms((moved-x).norm(dim=1))))
    table(folder/'motion.csv',records)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
