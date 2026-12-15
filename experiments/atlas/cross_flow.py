"""Transfer the training recipe unchanged to 5,000 unordered Lorenz observations."""
import argparse
from types import SimpleNamespace

import torch

from cross_derivative import ARMS, EXTRA, fit
from holdout import neighborhood
from origin_charts import probe
from origin_fit import fit as pretrain
from pilot import OUT, load, prepare, save_state
from report import table
import noise


def train(tag,seed,device):
    name = 'lorenz'
    p1 = f'{tag}/global'
    p2 = f'{tag}/start'
    pretrain(name,SimpleNamespace(tag=p1,mode='diffusion',data_seed=1,seed=seed,
                                 batch=256,steps=100000,device=device))
    data = prepare(name,1)[1]
    nn = neighborhood(data.numpy(),2)[0]
    cfg = SimpleNamespace(tag=p2,data_seed=1,source=p1,device=device,steps=6000,
                          probes=['transfer'],align=.5,nn=nn,pair_nn=40)
    probe(name,'diffusion',seed,cfg)
    src = f'{p2}/transfer/diffusion/s{seed}'
    target = f'{tag}/calibrated/s{seed}'
    noise.run(name,noise.arguments([target,src,name,'--device',device,'--seed',str(seed),'--local-time']))
    base = torch.load(OUT/src/'lorenz.pth',map_location='cpu',weights_only=True)
    records = []
    for arm in (*ARMS,*EXTRA):
        path = OUT/tag/arm/f's{seed}'/'lorenz.pth'
        if path.exists():
            raise FileExistsError(path)
        path.parent.mkdir(exist_ok=True,parents=True)
        net = load(name,src,device)
        stats = fit(net,data.to(device).contiguous(),arm,seed,3000)
        for k,v in net.state_dict().items():
            if '.decoder.' not in k and not torch.equal(v.cpu(),base['model'][k]):
                raise ValueError(k)
        records.append(dict(name=name,seed=seed,data_seed=1,source=src,arm=arm,nn=nn,**stats))
        save_state(path,dict(model=net.state_dict(),args=base['args'],data_seed=1,cross=records[-1]))
    table(OUT/tag/f'lorenz_{seed}_train.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    train(args.tag,args.seed,args.device)
