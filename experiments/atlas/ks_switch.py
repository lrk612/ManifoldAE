"""Separate the switch time, adapter weights and inference gate on KS."""
import argparse
from pathlib import Path

import torch

from pilot import OUT, ROOT
from connected_fit import inputs
from coverage_probe import checkpoint
from evidence import Calibrated, Evidence, NoiseEncoder, check
from noise import fit
from manifolds.run import EVAL_SEED
from pde.evaluate import SAMPLES, sample, generation_distance
from pde_transfer import even
from report import table


@torch.no_grad()
def run(cfg):
    folder = OUT/cfg.tag
    dest = folder/('native.csv' if cfg.refit else 'switch.csv')
    if dest.exists():
        raise FileExistsError(dest)
    states = {k:checkpoint(folder/f'{k}.pth') for k in ('plain','evidence')}
    cfg.start = states['plain']['start']
    model,_,x,scale,native,ds = inputs(cfg)
    model.requires_grad_(False).eval()
    local = states['plain']['ts']
    for key,s in states.items():
        if (s['mode'],s['start'],s['ts'],s['name'])!=(key,cfg.start,local,'ks'):
            raise ValueError('Use paired KS checkpoints.')
    evidence = Evidence(model.autoencoder,x,states['evidence']['seed'])
    for key in ('sensitivity','width2'):
        getattr(evidence,key).copy_(states['evidence'][key])
    truth = even(even(ds.flatten(0,1),1000),SAMPLES)
    train = even(x,SAMPLES)
    # Change only the initial sampling noise across replicates.
    seeds = [EVAL_SEED+i for i in range(5)]
    noises = [torch.randn(truth.shape,generator=torch.Generator().manual_seed(i)).to(x.device)
              for i in seeds]
    rows = []
    adapters = ('plain','evidence') if cfg.refit else ('off','plain','evidence')
    for adapter_name in adapters:
        if cfg.refit:
            state = states[adapter_name]
            torch.manual_seed(state['seed'])
        adapter = NoiseEncoder(x.shape[1]).to(x.device)
        if cfg.refit:
            cfg.batch,cfg.steps = state['batch'],state['steps']
            with torch.enable_grad():
                fit(model,adapter,x,native,cfg,routing=evidence if adapter_name=='evidence' else None)
        elif adapter_name!='off':
            adapter.load_state_dict(states[adapter_name]['adapter'])
        for gate,routing in [('plain',None),('evidence',evidence)]:
            if cfg.refit and gate!=adapter_name:
                continue
            net = Calibrated(model,adapter,routing).eval()
            check(net,x[:128],min(native,local))
            for ts in ([native] if cfg.refit else sorted({native,local})):
                for seed,noise in zip(seeds,noises):
                    row = dict(adapter=adapter_name,gate=gate,native=native,local=local,ts=ts,seed=seed)
                    for mode in ('soft','hard'):
                        pred,_ = sample(net,noise,ts,hard=mode=='hard')
                        row[mode+'_w1'] = generation_distance(truth,pred)*scale
                        row[mode+'_train_w1'] = generation_distance(train,pred)*scale
                    rows.append(row)
                print(adapter_name,gate,ts,rows[-len(seeds)]['soft_w1'],flush=True)
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--source',type=Path,default=ROOT)
    p.add_argument('--device',default='cuda')
    p.add_argument('--refit',action='store_true',help='Calibrate and sample at the original switch.')
    p.set_defaults(name='ks',sample_target=False)
    torch.set_num_threads(1)
    run(p.parse_args())
