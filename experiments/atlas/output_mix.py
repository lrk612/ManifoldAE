"""Score saved models using the observation-space Soft mixture and matching noise."""
import argparse
import torch

from pilot import OUT, SHAPES, MoE_BottleneckNet, load, prepare
from core import phase2
from core.model import decode_soft
from generate import score
from manifolds.run import EVAL_SEED, SAMPLES
from report import table
from topology import _mesh


@torch.no_grad()
def evaluate(name,tag,seed,device):
    ds,x,truth,ts,_ = prepare(name,seed)
    if tag=='v7':
        path = OUT/f'general/log/{name}/x64_z64/seed{seed}/MoE/model.pth'
        ck = torch.load(path,map_location='cpu',weights_only=True)
        k = ck['moe.gate.expert_embeddings'].shape[0]
        model = MoE_BottleneckNet(64,intrinsic_dim=k//2,n_experts=k)
        model.load_state_dict(ck)
    else:
        model = load(name,tag)
        if getattr(model,'data_seed',1)!=seed:
            raise ValueError('Wrong projection')
        ts = getattr(model,'switch_time',None) or ts
    model = model.to(device).eval()
    rng = torch.Generator().manual_seed(EVAL_SEED+(seed if seed!=1 else 0))
    initial = torch.randn(SAMPLES,64,generator=rng).to(device)
    # Verify the active core predictor on one late denoising step.
    xt = initial[:64]
    t = xt.new_full((len(xt),1),.99)
    f,g = model.moe.expert_outputs(model.autoencoder.encode(xt,t))
    torch.testing.assert_close(model(xt,t)[0],decode_soft(model.autoencoder.decode,f,g))
    y = phase2.sample(model,ds,initial_noise=initial,num_samples=SAMPLES,steps=100,
                      t_speciation=ts,hard=False)[0]
    if name=='lorenz':
        from flow_test import heldout
        from manifolds.evaluate import wasserstein_distance
        raw=heldout(ds).flatten(0,1)
        radius=(x-x.mean(0)).square().sum(-1).mean().sqrt()
        res=dict(w1=wasserstein_distance(truth.numpy(),ds.project_down(y.cpu().numpy())))
    else:
        from topology import _surface
        import numpy as np
        res=score(tag,name,'output',ds,truth.numpy(),y.cpu().numpy())
        points=_mesh(name,256**2 if name=='circle' else 256)[0]
        if name=='mobius':
            i=np.arange(256**2)
            points=_surface(name,(i//256+.5)*2*np.pi/256,(i%256+.5)/256-.5)
        raw=torch.from_numpy(points@ds.projection_matrix.T)
        radius=(raw-raw.mean(0)).square().sum(-1).mean().sqrt()
    net=model.double()
    errors=[]
    for block in raw.to(device=device,dtype=torch.double).split(512):
        t=block.new_full((len(block),1),.99)
        h=net.autoencoder.encode(.99*block,t)
        f,g=net.moe.expert_outputs(h)
        obs=decode_soft(net.autoencoder.decode,f,g)
        features=net.autoencoder.decode((f*g[...,None]).sum(1))
        errors.append(torch.stack(((obs-block).norm(dim=1),(features-block).norm(dim=1)),1))
    err=torch.cat(errors)/radius
    row = dict(name=name,seed=seed,tag=tag,K=net.moe.n_experts,ts=ts,
                output_rms=float(err[:,0].square().mean().sqrt()),
                feature_rms=float(err[:,1].square().mean().sqrt()),
                output_max=float(err[:,0].max()),feature_max=float(err[:,1].max()),
                output_w1=res['w1'],output_support=res.get('support'))
    if (OUT/tag/f'partition_{name}_128.csv').exists():
        from partition import compare
        item = next(r for r in compare(net,name,ds,128) if r['kind']=='output')
        row.update({'grid_'+k:v for k,v in item.items() if k not in ('kind','name')})
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('tags',nargs='+')
    p.add_argument('--names',nargs='+',choices=(*SHAPES,'lorenz'),default=SHAPES)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--device',default='cuda')
    cfg=p.parse_args()
    torch.set_num_threads(1)
    for tag in cfg.tags:
        folder = OUT/'output_mix'/tag
        folder.mkdir(parents=True,exist_ok=True)
        for name in cfg.names:
            dest=folder/f'{name}_{cfg.seed}.csv'
            if dest.exists():
                raise FileExistsError(dest)
            row=evaluate(name,tag,cfg.seed,cfg.device)
            print(row,flush=True)
            table(dest,[row])
