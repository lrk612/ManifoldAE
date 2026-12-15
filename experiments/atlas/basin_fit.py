"""Keep the initialization seed, capacity and chart losses fixed across covers."""
import argparse

import torch

import learn
from ability_fit import train_gate
from basin_scan import MODES,checkpoint,source,winners
from join_train import fit
from origin_charts import initialize
from origin_fit import digest
from pilot import OUT,SYSTEMS,load,save_state
from report import rows,table


def key(name,data_seed,seed,mode,trial):
    return f'{name}_{data_seed}_{seed}_{mode}_{trial}'


def choice(scores,name,data_seed,seed,mode,trial,reset=False):
    if len(scores)!=8 or [int(v['trial']) for v in scores]!=list(range(8)):
        raise ValueError('Incomplete candidate pool')
    identity = ('name','data_seed','seed','k','observations')
    if len({tuple(r.get(f) for f in identity) for r in scores})!=1:
        raise ValueError('Mixed candidate pools')
    selected = winners(scores,mode)
    arms = [a for a,t in selected.items() if t==trial]
    if not arms or (reset and 'local' not in arms):
        raise ValueError('Expected a selected trial')
    r = scores[trial]
    anchors = list(map(int,r['anchors'].split()))
    if ((r['name'],int(r['data_seed']),int(r['seed']))!=(name,data_seed,seed)
            or int(r['k'])!=len(set(anchors)) or len(anchors)!=int(r['k'])):
        raise ValueError('Mismatched cover')
    return r,anchors,'reset' if reset else '_'.join(arms)


def model(folder,name,device='cpu',initial=False):
    net = load(name,str((folder/'initial').relative_to(OUT)),device)
    if not initial:
        ck = torch.load(folder/'final.pth',map_location=device,weights_only=True)
        if key(ck['name'],ck['data_seed'],ck['seed'],ck['mode'],ck['trial'])!=folder.name:
            raise ValueError('Mismatched model')
        net.load_state_dict(ck['model'])
    return net.eval().requires_grad_(False)


def train(tag,name,data_seed,seed,mode,trial,reset=False,device='cuda',scan='basinScan'):
    scores = rows(OUT/scan/f'{name}_{data_seed}_{seed}'/'scores.csv')
    row,anchors,arms = choice(scores,name,data_seed,seed,mode,trial,reset)
    folder = OUT/tag/key(name,data_seed,seed,mode,trial)
    ck = checkpoint(name,data_seed,seed,mode)
    x = source(name,data_seed).high.contiguous()
    if not digest(x)==row['observations']==ck['meta']['observations']:
        raise ValueError('Changed training data')
    state = initialize(ck['model'],seed,reset)
    decoder = digest(torch.cat([v.flatten() for k,v in state.items() if k.startswith('decoder.')]))
    folder.mkdir(parents=True,exist_ok=False)
    cfg = learn.arguments([str((folder/'initial').relative_to(OUT)),name,'--endpoint-only',
                           '--seed',str(seed),'--align','.5','--device',device,'--nn','40',
                           '--factor',str(len(anchors)//SYSTEMS[name][0])])
    learn.train(name,cfg,data_seed=data_seed,anchors=anchors,initial=state,
                observations=(x,None,SYSTEMS[name][0]))
    net = model(folder,name,device,initial=True)
    x = x.to(device)
    gate = train_gate(net,x,seed,'set',.05)
    info = fit(net,x,seed,'difference')
    if (gate['new']!=info['gate'] or info['observations']!=row['observations']
            or net.moe.n_experts!=len(anchors) or any(
                not torch.equal(v.cpu(),ck['model'][k]) for k,v in net.autoencoder.state_dict().items()
                if not k.startswith('decoder.'))):
        raise ValueError('Changed partition, Phase 1 encoder, observations or capacity')
    meta = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,arms=arms,
                reset=int(reset),k=len(anchors),decoder=decoder)
    save_state(folder/'final.pth',dict(**meta,model=net.state_dict()))
    torch.testing.assert_close(model(folder,name,device).state_dict(),net.state_dict(),atol=0,rtol=0)
    table(folder/'training.csv',[dict(**meta,initial_steps=cfg.steps,gate_steps=gate['steps'],
                                      failures=gate['new_failed'],**info)])


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('name')
    p.add_argument('data_seed',type=int)
    p.add_argument('seed',type=int)
    p.add_argument('mode',choices=MODES)
    p.add_argument('trial',type=int)
    return p


if __name__=='__main__':
    p = arguments()
    p.add_argument('--scan',default='basinScan')
    p.add_argument('--reset',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
