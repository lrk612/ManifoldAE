"""Select a cover and fit the experts from Phase 1 using only training observations."""
import argparse
from pathlib import Path

import torch

import learn
import refine
import noise
from admission import audit
from bridges import evaluate as probe
from edge_cover import core_splits, screen
from holdout import neighborhood
from pilot import OUT, ROOT, SYSTEMS, prepare, load
from report import table


def fit(name,args):
    _,x,_,_,_ = prepare(name,args.data_seed)
    d = SYSTEMS[name][0]
    nn,small,large,shared = neighborhood(x.numpy(),d)
    folder = OUT/args.tag
    folder.mkdir(exist_ok=True,parents=True)
    dest = folder/f'{name}.pth'
    log = folder/f'choices_{name}.csv'
    if dest.exists() or log.exists():
        raise FileExistsError(f'Use a fresh tag for {name}.')
    rows = []
    for attempt in range(args.restarts+1):
        seed = args.seed+1000*attempt
        common = ['--device',args.device,'--seed',str(seed)]
        start = args.tag+f'/fit{attempt}'
        final = args.tag+f'/refine{attempt}'
        for tag in (start,final):
            if (OUT/tag/f'{name}.pth').exists():
                raise FileExistsError(f'{name}: previous weights at {tag}')
        row = dict(name=name,data_seed=args.data_seed,seed=seed,attempt=attempt,nn=nn,
                   small=small,large=large,shared=shared,K=None,passed=0,max_error=None,
                   max_secant=None,decision='no_cover')
        rows.append(row)
        try:
            cfg = learn.arguments([start,name,'--auto','--edge-aware','--nn',str(nn),*common])
            if args.fine_boundary and shared is not None and shared>=d+1:
                trial = list(screen(x.numpy(),d,[seed],nn))[-1]
                if not trial['accepted']:
                    continue
                split = core_splits(x.numpy(),d,nn,seed,trial['K'])
                row.update(K=trial['K'],split_ids=' '.join(map(str,split)))
                if split:
                    row['decision'] = 'split_core'
                    continue
                # Reproduce the same accepted centers without screening twice.
                cfg.auto = cfg.edge_aware = False
                cfg.factor = trial['K']//d
            learn.train(name,cfg,data_seed=args.data_seed,log_root=args.log_root)
        except learn.NoCover:
            continue
        cfg = refine.arguments([final,start,name,'--uniform','--noise','.0001',*common])
        refine.refine(name,cfg,data_seed=args.data_seed,log_root=args.log_root)
        net = load(name,final).eval().double()
        checks = audit(net,x.double(),d)
        row.update(K=len(checks),passed=sum(r['accepted'] for r in checks),
                   max_error=max((r['max_error'] for r in checks if r['max_error'] is not None),default=None),
                   max_secant=max((r['max_secant'] for r in checks if r['max_secant'] is not None),default=None),
                   decision='rejected')
        print(name,attempt,row['passed'],row['K'],flush=True)
        if row['passed']!=len(checks):
            continue
        if args.check_midpoints:
            # A passing set of observed points can still hide folds in a sampling gap.
            tests = [probe(net.to(args.device),x.double().to(args.device),k) for k in (40,120)]
            row.update(probe_error=max(t['max_error'] for t in tests),
                       probe_change=max(t['max_change'] for t in tests),
                       violations=sum(t['above_threshold'] for t in tests))
            print('MIDPOINTS',name,seed,tests,flush=True)
            if not all(t['passed'] for t in tests):
                row['decision'] = 'gap'
                continue
        noise.run(name,noise.arguments([args.tag,final,name,'--local-time',*common]),data_seed=args.data_seed)
        row['decision'] = 'accepted'
        break
    table(log,rows)
    print('RESULT',rows[-1],flush=True)
    return dest if dest.exists() else None


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('names',nargs='+',choices=SYSTEMS)
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--restarts',type=int,default=3)
    p.add_argument('--fine-boundary',action='store_true',
                   help='Check the fully supervised interior with half-size PCA neighborhoods.')
    p.add_argument('--check-midpoints',action='store_true',
                   help='Check reconstruction and secants at two scales of quadratic midpoints.')
    p.add_argument('--log-root',type=Path,default=ROOT/'log')
    p.add_argument('--device',default='cuda')
    a=p.parse_args()
    if a.restarts<0:
        p.error('Provide a nonnegative restart budget')
    torch.set_num_threads(1)
    for system in a.names:
        fit(system,a)
