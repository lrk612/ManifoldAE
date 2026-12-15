"""Fixed experts. Does penalizing valid reconstructions fragment the chart boundary?"""
import torch

import disk
from echo_edges import build
from echo_gate import fit,penalty
from echo_hold import FRESH
from echo_merge import OUT,TEST,arguments,digest,key,load,source,starting,heldout,band,table
from echo_probe import account,diagnose
from report import rows
from verify import encode


UNSEEN = 451194


def selective(prior,risk):
    """Scale the correction by the risk near the original winners, without hard selection."""
    u = ((risk-.025)/.025).clamp(0.,1.)
    a = ((8*prior).softmax(1)*u.square()*(3-2*u)).sum(1,keepdim=True)
    return prior-a*penalty(risk)


def compare(net,x,w,scale,radius,split,conditional=False):
    prior,y,e,_,risk = diagnose(net,x,w,scale,radius)
    first = prior-penalty(risk)
    other = selective(prior,risk) if conditional else prior-penalty(risk,start=.05)
    a,b = account(x,y,first,radius)
    u,v = account(x,y,other,radius)
    stats = build(x,10)(e,first,other)
    return dict(test_seed=split,observations=digest(x),before_soft=a,before_hard=b,soft=u,hard=v,
                candidate_xor=int((band(first)!=band(other)).sum()),**stats)


@torch.no_grad()
def surfaces(net,name,seed,w,scale,reference,conditional=False):
    results = []
    for size in (192,384):
        native,_,_,_,simplices = disk._mesh(name,size)[:5]
        mat = disk.ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix
        x = torch.from_numpy(native@mat.T)
        prior,y,e,_,risk = diagnose(net,x,w,scale,reference)
        coord = [torch.stack([m.encoder(h) for m in net.moe.experts],1)
                 for h in (encode(net,p) for p in x.split(1024))]
        z = torch.cat(coord).numpy()
        first = prior-penalty(risk)
        policies = [('selective',selective(prior,risk))] if conditional else [
            ('prior',prior),('metric',first),('tolerance',prior-penalty(risk,start=.05))]
        for label,s in policies:
            valid = band(s)&(e<=.05)
            a,b = account(x,y,s,reference)
            info = dict(arm=label,n=size,vertices=len(x),observations=digest(x),
                        soft=a,hard=b,changed=int((s.argmax(1)!=first.argmax(1)).sum()),
                        candidate_xor=int((band(s)!=band(first)).sum()),
                        covered=int(valid.any(1).sum()),double_ok=int((valid.sum(1)>1).sum()),
                        overlap=int((band(s).sum(1)>1).sum()))
            for domain,margin in [('A',0.),('U',.5)]:
                for k in range(s.size(1)):
                    stats = disk.check(simplices,s.numpy(),z[:,k],k,margin)
                    if stats is None:
                        stats = dict(expert=k,margin=margin,pieces=0,disk=0,pl_pass=0)
                    results.append(dict(**info,domain=domain,**stats))
    return results


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    stem = key(name,data_seed,seed,mode,trial)
    src = OUT/'echoMerge'/stem
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    original = starting(name,data_seed,seed,mode,trial)
    net = load(src,original)
    ds = source(name,data_seed)
    w,s,r = fit(net,ds.high.contiguous().double())
    record, = rows(src/'branch.csv')
    if record['weight']!=digest(w):
        raise ValueError('Different calibrated gate')
    info = dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,stem=stem,weight=digest(w))
    conditional = tag=='echoSelective'
    if name=='lorenz':
        splits = (TEST,FRESH,UNSEEN) if conditional else (TEST,FRESH)
        records = [compare(net,heldout(ds,split).flatten(0,1).double(),w,s,r,split,conditional)
                   for split in splits]
        table(dest/'tracks.csv',[dict(**info,**v) for v in records])
    elif name=='klein':
        records = surfaces(net,name,data_seed,w,s,r,conditional)
        table(dest/'surface.csv',[dict(**info,**v) for v in records])
    else:
        raise ValueError('Only the two flagged charts and the Lorenz validation are scheduled')


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))


def collect(root,out):
    from echo_controls import intervals
    from basin_report import check
    from echo_report import same
    from collections import defaultdict
    surfaces = []
    for trial in (3,7):
        path = root/'echoMargin'/f'klein_1_11_diffusion_{trial}'
        mesh = rows(path/'surface.csv')
        parts = defaultdict(list)
        for row in mesh:
            parts[row['n'],row['domain'],row['arm']].append(row)
            check(row['stem']==path.name and 0<=int(row['double_ok'])<=int(row['overlap'])<=int(row['vertices'])
                  and int(row['vertices'])==int(row['n'])**2 and int(row['covered'])<=int(row['vertices']),path)
        check(len(parts)==12 and len(mesh)==96,path)
        for (n,d,a),g in parts.items():
            check([v['expert'] for v in g]==list(map(str,range(8))) and
                  all(v['observations']==parts[n,d,'metric'][0]['observations'] for v in g),path)
            if a=='metric':
                for v in g:
                    ref, = [r for r in out['clip'] if r['trial']==str(trial) and
                            r['domain']==d and r['n']==n and r['expert']==v['expert']]
                    check(all(v[c]==ref[c] for c in ('pieces','components','folds','pl_pass','weight')),path)
        surfaces.extend(mesh)
    pairs = []
    for ref in out['merge_paired']:
        if ref['name']!='lorenz':
            continue
        file = root/'echoMargin'/ref['stem']/'tracks.csv'
        row, = [r for r in rows(file) if r['test_seed']==ref['test_seed']]
        intervals(row)
        check(row['observations']==ref['observations'] and
              all(row['before_'+f]==ref['after_'+f] for f in
                  ('bad','switches','fail','covered','overlap','double_ok','band_components')) and
              same(dict(soft=row['before_soft'],hard=row['before_hard']),ref,['soft','hard']),file)
        pairs.append(row)
    check(len(pairs)==36,'Incomplete tolerance control')
    out['margin_tracks'],out['margin_clip'] = pairs,surfaces
    if not (root/'echoSelective').exists():
        return
    for stem in sorted({v['stem'] for v in pairs}):
        path = root/'echoSelective'/stem
        sample = rows(path/'tracks.csv')
        check([int(v['test_seed']) for v in sample]==[TEST,FRESH,UNSEEN] and
              len({v['observations'] for v in sample})==3,path)
        for row in sample:
            intervals(row)
            check(row['stem']==stem and row['weight']==sample[0]['weight'],path)
            if int(row['test_seed'])!=UNSEEN:
                ref, = [v for v in pairs if v['stem']==stem and v['test_seed']==row['test_seed']]
                check(all(ref[k]==v for k,v in row.items() if k.startswith('before_') or
                          k in ('weight','observations','n','unavailable')),path)
            out['selective_tracks'].append(row)
    for stem in sorted({v['stem'] for v in surfaces}):
        path = root/'echoSelective'/stem
        mesh = rows(path/'surface.csv')
        control = [v for v in surfaces if v['stem']==stem and v['arm']=='metric']
        check(len(mesh)==len(control)==32,path)
        for row,ref in zip(mesh,control):
            check(row['arm']=='selective' and all(ref[f]==row[f] for f in
                  ('stem','n','expert','domain','observations','weight','vertices')) and
                  0<=int(row['double_ok'])<=int(row['overlap'])<=int(row['vertices']) and
                  int(row['covered'])<=int(row['vertices']),path)
        out['selective_clip'].extend(mesh)
