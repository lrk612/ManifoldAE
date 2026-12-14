"""Choose a fixed decoder and coordinate update per chart, using the training archive only."""
import copy
import hashlib

import torch

import bounded_shift
from chart_tracks import archive
from connected_fit import inputs
import gate_direction_double
from matched_projection import Project,wrap
from pilot import OUT
from report import rows,table
import scale_data
from scale_eval import options,run
from scale_fit import build,identity
from scale_policy import tie_points
import spatial_audit
from spatial_audit import counts
from spatial_fit import margins
from verify import encode


PARENTS = {'base':'base','second':'base','field':'field','matched':'field',
           'margin':'margin','aligned':'margin'}
RULES = ('admit','preserve')


def candidate_models(fitted):
    return {tag:(fitted[parent] if tag==parent else wrap(fitted[parent]))
            for tag,parent in PARENTS.items()}


def apply(fitted,tags):
    """All branches return equally wide features, including the zero displacement."""
    out = copy.deepcopy(fitted['field'])
    if len(tags)!=out.moe.n_experts:
        raise ValueError('Missing chart decisions.')
    for k,(e,tag) in enumerate(zip(out.moe.experts,tags)):
        parent = PARENTS[tag]
        layer = e.decoder.shift
        if parent=='base':
            layer.coeff.zero_()
        elif parent=='margin':
            layer.load_state_dict(fitted[parent].moe.experts[k].decoder.shift.state_dict())
        if tag!=parent:
            e.encoder = Project(e.encoder,None if parent=='base' else layer)
    return out.eval().requires_grad_(False)


def decide(records):
    """Separate basic training admission from the extra archive conditions."""
    base = records['base']
    if not base['accepted']:
        raise ValueError('Training chart failed before the update.')
    for r in records.values():
        r['eligible'] = int(r['accepted'] and all(r[key]<=base[key] for key in
                            ('mse','errors','bad','outside','tie_errors')))
    admit = min((tag for tag,r in records.items() if r['accepted']),key=lambda t:records[t]['mse'])
    keep = min((tag for tag,r in records.items() if r['eligible']),
               key=lambda t:tuple(records[t][key] for key in ('tie_errors','outside','mse')))
    return dict(admit=admit,preserve=keep)


@torch.no_grad()
def choose(fitted,train,points,train_idx,tracks):
    models = candidate_models(copy.deepcopy(fitted))
    for m in models.values():
        m.double()
    ref = models['base']
    train,points = train.double(),points.double()
    if not torch.equal(points[train_idx],train):
        raise ValueError('Changed training observations.')
    h = torch.cat([encode(ref,v) for v in points.split(512)])
    mask = margins(ref,h)>0
    owner = ref.moe.gate(h[train_idx]).argmax(1)
    rr = (train-train.mean(0)).square().sum(1).mean()
    crossings = list(tie_points(ref,tracks))
    report = []
    for k in range(ref.moe.n_experts):
        ids = mask[:,k]
        idx = train_idx[ids[train_idx]]
        local = ids.long().cumsum(0)[idx]-1
        target = mask[ids].clone()
        target[:,k] = False
        shared = target.any(1)
        x,v = points[ids],h[ids]
        n = len(x)
        if crossings:
            ties = torch.cat([u[(pair==k).any(1)] for u,pair in crossings])
            if len(ties):
                x = torch.cat([x,ties])
                v = torch.cat([v,encode(ref,ties)])
        residuals,stats = {},{}
        for tag,net in models.items():
            expert = net.moe.experts[k]
            y = torch.cat([net.autoencoder.decode(expert(u)[0]) for u in v.split(512)])
            r = y-x
            if not torch.isfinite(r).all():
                raise ArithmeticError('Nonfinite candidate.')
            err = r.norm(dim=1)>.05*rr.sqrt()
            d = expert.encoder(v[:1]).shape[1]
            # Independently check every pair of the original admission set.
            p = x[local]
            a = r[local]
            num = counts(p,a,{'self':a})['self'][1]
            ok = int((owner==k).sum())>=d+1 and not err[local].any() and not num
            outside = 0
            if shared.any():
                membership = torch.cat([margins(ref,encode(ref,u)) for u in y[:n][shared].split(512)])
                outside = int(((membership<=0)&target[shared]).sum())
            stats[tag] = dict(expert=k,tag=tag,train_n=len(idx),train_errors=int(err[local].sum()),
                              train_bad=num,accepted=int(ok),sites=len(x),ties=len(x)-n,
                              mse=float(r[:n].square().sum()/n/rr),errors=int(err.sum()),
                              tie_errors=int(err[n:].sum()),ordered=int(target.sum()),outside=outside)
            residuals[tag] = r
        original = residuals.pop('base')
        all_counts = counts(x,original,residuals)
        for tag,r in stats.items():
            r['bad'] = all_counts['second'][1] if tag=='base' else all_counts[tag][2]
        selected = decide(stats)
        for tag,r in stats.items():
            report.append(dict(**r,**{rule:int(t==tag) for rule,t in selected.items()}))
        print(k,selected,flush=True)
    return report


def assignments(log,K):
    result = {}
    for rule in RULES:
        ordered = sorted((r for r in log if int(r[rule])),key=lambda r:int(r['expert']))
        tags = [r['tag'] for r in ordered]
        if [int(r['expert']) for r in ordered]!=list(range(K)) or any(t not in PARENTS for t in tags):
            raise ValueError('Incomplete training choices.')
        result[rule] = tags
    return result


def fingerprint(ref,x,tracks):
    key = hashlib.sha256(identity(ref,x).encode())
    # The coordinate damping factors are Python attributes, not model buffers.
    key.update(repr([float(e.encoder.strength) for e in ref.moe.experts]).encode())
    for path in tracks:
        key.update(str((tuple(path.shape),path.dtype)).encode())
        key.update(path.detach().cpu().numpy().tobytes())
    return key.hexdigest()


def fit(cfg):
    net,_,x,_,_,_ = inputs(cfg)
    ref = build(net,x,cfg.fit)['base']
    tracks = scale_data.training(cfg,x,tracks_only=True)
    pts,idx,_ = archive(x,tracks)
    maps,_ = bounded_shift.learn(ref,pts)
    fitted = bounded_shift.install(ref,maps)
    log = choose(fitted,x,pts,idx,[t.to(x) for t in tracks])
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/'choices.csv',log)
    state = {t:[m.cpu().state_dict() for m in maps[t]] for t in ('field','margin')}
    torch.save(dict(digest=fingerprint(ref,x,tracks),maps=state,assignment=assignments(log,ref.moe.n_experts)),
               dest/'selected.pth')


def restore(cfg,models,x):
    folder = OUT/cfg.weights
    data = torch.load(folder/'selected.pth',map_location='cpu',weights_only=True)
    ref = models['base']
    if data['digest']!=fingerprint(ref,x,scale_data.training(cfg,x,tracks_only=True)):
        raise ValueError('Different model or admission observations.')
    selection = assignments(rows(folder/'choices.csv'),ref.moe.n_experts)
    if selection!=data['assignment']:
        raise ValueError('Selection no longer matches the fitted model.')
    maps = {t:[bounded_shift.Shift(**s) for s in states] for t,states in data['maps'].items()}
    fitted = bounded_shift.install(ref,maps)
    return fitted,selection


def prepare(cfg,models,x):
    fitted,selection = restore(cfg,models,x)
    ref = fitted['base']
    return dict(base=ref,**{key:apply(fitted,tags) for key,tags in selection.items()})


if __name__=='__main__':
    cfg = options(spatial=True,audit=True)
    if cfg.check=='double':
        gate_direction_double.main(cfg,prepare,extra=(20270314,20270321))
    elif cfg.check in ('training','overlap'):
        cfg.fresh = cfg.check=='overlap'
        spatial_audit.main(cfg,prepare,scan=False)
    elif cfg.weights:
        run(cfg,prepare)
    else:
        fit(cfg)
