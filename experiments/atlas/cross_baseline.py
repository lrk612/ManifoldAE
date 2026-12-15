"""Compare the v7 training strategy at matched architecture and sampling schedule."""
import argparse
import torch

from pilot import OUT, SHAPES, SYSTEMS, MoE_BottleneckNet, prepare, save_state, smooth
from core import phase2
from origin_fit import digest
from origin_charts import read
from origin_geometry import geometry
from origin_report import SEEDS, take
from report import table
from cross_sample import run
import noise


def baseline(tag,name,seed,device):
    folder = OUT/tag
    source = f'{tag}/v_loss/s{seed}'
    target = f'{tag}/calibrated/s{seed}'
    dest = OUT/source/f'{name}.pth'
    adapter_path = OUT/target/f'{name}.pth'
    if dest.exists() or adapter_path.exists():
        raise FileExistsError(dest)
    for path in (dest,adapter_path):
        path.parent.mkdir(parents=True,exist_ok=True)
    p1 = read('originP1',name,'diffusion',seed,1)
    x = prepare(name,1)[1]
    if digest(x)!=p1['meta']['observations'] or len(x)!=5000:
        raise ValueError('Unpaired observations')
    ref = take(OUT/'originStrong'/f's{seed}'/f'{name}.csv',system=name,seed=seed)
    ts, = {float(r['switch']) for r in ref if r['stage']=='original'}
    d = SYSTEMS[name][0]
    torch.manual_seed(seed)
    net = MoE_BottleneckNet(64,intrinsic_dim=d,n_experts=4*d).to(device)
    net.autoencoder.load_state_dict(p1['model'])
    smooth(net.autoencoder,18.)
    smooth(net.moe,6.)
    # 15 full batches and one short batch per epoch. Reuse the actual loss,
    # regularizers, sampling distribution and LR from core.phase2.
    epochs,batch = 375,320
    history = phase2.train(x,net,n_epochs=epochs,batch_size=batch,lr=1.e-3,
                           t_speciation=ts,cuda_graph=device.startswith('cuda'))
    if len(history)!=epochs or any(not torch.equal(v.cpu(),p1['model'][k])
                                  for k,v in net.autoencoder.state_dict().items()):
        raise ValueError('Changed backbone or epoch budget')
    params = dict(beta=18.,local_beta=6.,seed=seed,K=4*d,steps=epochs*((len(x)+batch-1)//batch))
    save_state(dest,dict(model=net.state_dict(),args=params,data_seed=1))
    cfg = noise.arguments([target,source,name,'--device',device,'--seed',str(seed)])
    net.eval().requires_grad_(False)
    torch.manual_seed(seed)
    adapter = noise.NoiseEncoder(64).to(device)
    noise.fit(net,adapter,x.to(device),ts,cfg)
    save_state(adapter_path,dict(adapter=adapter.state_dict(),source=source,args=vars(cfg),ts=ts))
    meta = dict(name=name,arm='v_loss',observations=digest(x),batch=batch,epochs=epochs,
                count=epochs*len(x),switch=ts,adapter_steps=cfg.steps,**params)
    table(folder/f'{name}_{seed}_train.csv',[meta])
    row = geometry(net.cpu().double(),name,1)
    table(folder/f'{name}_{seed}_eval.csv',[dict(**meta,**row)])
    run(tag,tag,name,seed,device,matched=True)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,choices=SEEDS,required=True)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    baseline(args.tag,args.name,args.seed,args.device)
