"""Compare tied and unordered routing without changing a single expert."""
import argparse
import copy

import torch

from arc_search import knots
from coverage_probe import checkpoint
from pact_bank import inputs_for_pairs
from pact_loss import fit
from pact_members import membership
from pilot import OUT,save_state
from rank_swap import calibrate
from report import table
from step_eval import arguments
from verify import encode


ARMS = ('matched','consistent','unordered','random')


@torch.no_grad()
def pairs(s,e,pair):
    """Both sides must have a good chart, with no member shared anywhere."""
    member = s.amax(2,keepdim=True)-s<.5
    active = member.any(1)[pair]
    accurate = (member&(e<=.05)).all(1).any(1)[pair].all(1)
    common = (active[:,0]&active[:,1]).any(1)
    top = s.argmax(2)[pair]
    disjoint_top = ~(top[:,0,:,None]==top[:,1,None,:]).any((1,2))
    return dict(n=len(pair),covered=int(accurate.sum()),different=int(disjoint_top.sum()),
                still_shared=int((disjoint_top&common).sum()),apart=int((~common).sum()),
                passed=int((~common&accurate).sum()))


@torch.no_grad()
def saved(net,start,x,meta,folder,tag,match):
    model = copy.deepcopy(net).double()
    g = model.moe.gate
    h = encode(model,x.double())
    ref = start.moe.gate(h)
    s = g(h)
    factor = float(calibrate(s,ref)) if match else 1.
    g.expert_embeddings.mul_(factor)
    after = g(h)
    def count(v):
        return int((v.amax(1,keepdim=True)-v<.5).sum())-len(v)
    if match and (count(after)!=count(ref) or not torch.equal(after.argmax(1),s.argmax(1))):
        raise ArithmeticError('Invalid calibration.')
    for name,v in model.state_dict().items():
        if not name.startswith('moe.gate.') and not torch.equal(v,start.state_dict()[name]):
            raise ArithmeticError('An expert or backbone changed.')
    folder.mkdir()
    state,cfg = meta
    save_state(folder/f'{cfg.name}.pth',dict(state,model=model.float().state_dict(),
               corridor=dict(mode=tag,start=cfg.start,models=cfg.models,bank=cfg.bank,
                             seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,plans=cfg.plans)))
    # Report actual float32 checkpoint behavior after converting back to double.
    model.double()
    result = dict(tag=tag,factor=factor,initial=count(ref),unscaled=count(s),final=count(g(h)))
    if match and result['final']!=result['initial']:
        raise ArithmeticError('Float storage changed the membership count.')
    return model,result


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    base,x,ts,unit,bank,ids,edges = inputs_for_pairs(cfg)
    state = checkpoint(OUT/cfg.models/'grow_wide'/f'{cfg.name}.pth')
    raw = checkpoint(OUT/cfg.plans/'targets.pth')
    if (raw['name'],raw['start'],raw['bank'])!=(cfg.name,cfg.start,cfg.bank):
        raise ValueError('Mismatched plan.')
    ref = copy.deepcopy(base).double()
    points = knots(edges,2).to(x)
    with torch.no_grad():
        v = points.flatten(0,1)
        h = torch.cat([encode(base,p) for p in v.split(1024)]).view(len(ids),3,-1)
        err = membership(base,v,unit)[1].view(len(ids),3,-1)
        # The experts and backbone never move. Cache nine samples once per used edge.
        used,remap = bank['pair'][torch.cat([bank['high'],bank['random']])].unique(return_inverse=True)
        probes = dict(zip(('high','random'),remap.chunk(2)))
        fine = knots(tuple(t[used] for t in edges),8).flatten(0,1)
        fe = membership(ref,fine,unit)[1].view(len(used),9,-1)
        fh = torch.cat([encode(ref,p) for p in fine.split(1024)])
    scores,settings = [],[]
    for arm in ['start',*cfg.arms]:
        net = copy.deepcopy(base)
        if arm!='start':
            key = {'unordered':'high_original','random':'random_original'}.get(arm,'high_'+arm)
            plan = {k:v.to(x.device) for k,v in raw['targets'][key].items()}
            fit(net,x,h,err,plan,arm,ts,cfg)
        for tag in (['raw','unordered'] if arm=='unordered' else [arm]):
            model,row = saved(net,ref,x,(state,cfg),dest/tag,tag,tag not in ('start','raw'))
            settings.append(row)
            print(row,flush=True)
            with torch.no_grad():
                logits = model.moe.gate(fh).view(len(used),9,-1)
                for parts in (2,8):
                    for subset in ('high','random'):
                        a = pairs(logits[:,::8//parts],fe[:,::8//parts],probes[subset])
                        scores.append(dict(tag=tag,subset=subset,parts=parts,**a))
                        if parts==8 and subset=='high':
                            print(tag,subset,a,flush=True)
    table(dest/'scores.csv',scores)
    table(dest/'settings.csv',settings)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--plans',required=True)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--batch',type=int,default=120)
    p.add_argument('--arms',nargs='+',choices=ARMS,default=ARMS)
    run(arguments(parser=p))
