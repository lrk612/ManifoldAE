"""Track the same held-out trajectory edges before and after gate training."""
import argparse
import torch

from pilot import OUT, load, prepare
from flow_test import heldout
from verify import encode
from report import table
from reroute import neighborhood_targets


def compare(error,base,gate):
    """Error is indexed by trajectory, time and expert. Never join trajectories."""
    if not all(torch.isfinite(a).all() for a in (error,base,gate)):
        raise ValueError('Nonfinite reconstruction error or gate logit.')
    good = error<=.05
    previous,owner = base.argmax(-1),gate.argmax(-1)
    def picked(ids):
        return good.gather(-1,ids[...,None]).squeeze(-1)
    left,right = owner[:,:-1],owner[:,1:]
    switches = left!=right
    ref = previous[:,:-1]!=previous[:,1:]
    pair = (good[:,:-1]&good[:,1:]).gather(-1,torch.stack((left,right),-1)).all(-1)
    support = gate.amax(-1,keepdim=True)-gate<.5
    idx = torch.arange(owner.numel(),device=owner.device).view_as(owner)
    common = neighborhood_targets(good.flatten(0,1),(idx[:,:-1].flatten(),idx[:,1:].flatten()))
    actual = common.gather(1,owner.reshape(-1,1)).flatten()
    return dict(points=owner.numel(),none_ok=int((~good.any(-1)).sum()),
                no_common=int((~common.any(1)).sum()),neighborhood_bad=int((~actual).sum()),
                owner_bad=int((~picked(owner)).sum()),
                rescued=int((~picked(previous)&picked(owner)).sum()),
                damaged=int((picked(previous)&~picked(owner)).sum()),
                unsupported=int((support&~good).any(-1).sum()),
                fixed=int(ref.sum()),retained=int((ref&switches).sum()),
                retained_ok=int((ref&switches&pair).sum()),
                removed_ok=int((ref&~switches&pair).sum()),
                added=int((~ref&switches).sum()),added_ok=int((~ref&switches&pair).sum()),
                switches=int(switches.sum()),both=int((switches&pair).sum()))


@torch.no_grad()
def run(runs,kinds):
    ds,x,_,_,_ = prepare('lorenz',1)
    tracks = heldout(ds)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    for run in runs:
        folder = OUT/run
        dest = folder/'closed.csv'
        if dest.exists():
            raise FileExistsError(dest)
        tags = [run+'/'+tag for tag in kinds]
        saved = [torch.load(OUT/tag/'lorenz.pth',map_location='cpu',weights_only=True) for tag in tags]
        sources = {ck['reroute']['source'] for ck in saved}
        if len(sources)!=1:
            raise ValueError('A paired comparison requires the same source.')
        source, = sources
        model = load('lorenz',source)
        h = encode(model,tracks.flatten(0,1))
        err = torch.stack([(model.autoencoder.decode(e(h)[0])-tracks.flatten(0,1)).norm(dim=1)
                           for e in model.moe.experts],dim=-1)/radius
        error = err.unflatten(0,tracks.shape[:2])
        base = model.moe.gate(h).unflatten(0,tracks.shape[:2])
        rows = [dict(source=source,tag=source,**compare(error,base,base))]
        for tag,ck in zip(tags,saved):
            for key,val in model.state_dict().items():
                if not key.startswith('moe.gate.') and not torch.equal(val,ck['model'][key]):
                    raise ValueError(f'Unpaired weights at {key}')
            model.load_state_dict(ck['model'])
            gate = model.moe.gate(h).unflatten(0,tracks.shape[:2])
            rows.append(dict(source=source,tag=tag,**compare(error,base,gate)))
        table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('runs',nargs='+')
    p.add_argument('--kinds',nargs='+',default=['point','graph'])
    torch.set_num_threads(1)
    cfg = p.parse_args()
    run(cfg.runs,cfg.kinds)
