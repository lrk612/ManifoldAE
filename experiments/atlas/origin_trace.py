"""Locate outliers in global sampling before and after endpoint training."""
import argparse

import torch

from origin_charts import read
from origin_fit import BottleneckNet,digest
from pilot import OUT, SHAPES, prepare, smooth
from core.sampling import euler
from manifolds.run import SAMPLES,EVAL_SEED
from report import table


@torch.no_grad()
def trace(model,dataset,pool,draw):
    noise = torch.randn((SAMPLES,64),generator=torch.Generator().manual_seed(draw))
    center = pool.mean(0)
    radius = (pool-center).square().sum(1).mean().sqrt()
    history = []
    times = []
    def predict(x,t):
        y = model(x,t)
        history.append((y-center).norm(dim=1)/radius)
        times.append(t[0,0])
        return y,None

    samples = euler(model,dataset,predict,noise,'x',SAMPLES,100,False,.01,False,512)[0]
    pred = torch.stack(history)
    final = (samples-center).norm(dim=1)/radius
    if not torch.isfinite(final).all():
        raise FloatingPointError(draw)
    above = (pred>10).any(1).nonzero().flatten()
    k = int(final.argmax())
    return dict(draw=draw,initial=digest(noise),n=SAMPLES,
                first_above_10=float(times[int(above[0])]) if len(above) else None,
                prediction_max=float(pred.max()),final_above_10=int((final>10).sum()),
                final_median=float(final.median()),final_p95=float(final.quantile(.95)),
                final_max=float(final[k]),worst_particle=k)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--device',default='cuda')
    args = p.parse_args()
    torch.set_num_threads(1)
    ds,x,_,_,_ = prepare(args.name,1)
    dest = OUT/args.tag/f's{args.seed}'
    dest.mkdir(parents=True,exist_ok=True)
    rows = []
    for stage,source in [('original','originP1'),('distilled','originD1')]:
        ck = read(source,args.name,'diffusion',args.seed,1)
        model = smooth(BottleneckNet(64),18.).eval().to(args.device)
        model.load_state_dict(ck['model'])
        for draw in (EVAL_SEED,9571,9572):
            row = trace(model,ds,x.to(args.device),draw)
            rows.append(dict(system=args.name,seed=args.seed,stage=stage,**row))
    table(dest/f'{args.name}.csv',rows)
