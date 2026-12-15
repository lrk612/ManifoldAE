"""Replay the same visible 16x Lorenz roots under the original, frozen router."""
import math

import torch

from chart_boundary import branches
from report import rows,table
from slope_fit import OUT,arguments,digest,key,restore,source
from span_flow import FRESH,Tracks,lineage
from span_flow_report import METRICS,ledger,validate
from verify import encode


ARMS = ('base','head','decoder','anchor','local','retain','guard')
SITE = ('id','path','lo16','hi16','frame','src','dst','third','speed')
TOL = 1.e-10


def archive(folder,meta,parents,radius):
    summary, = [r for r in rows(folder/'summary.csv') if r['arm']=='prior' and r['grid']=='16']
    events = [r for r in rows(folder/'ties.csv') if r['arm']=='prior']
    if (not math.isclose(float(summary['radius']),radius,rel_tol=1.e-12) or
            list(map(int,summary['parents'].split()))!=parents or
            any(r[k]!=str(v) for r in [summary,*events] for k,v in meta.items())):
        raise ValueError(f'Different prior archive: {folder}')
    _,layers = ledger(events,parents)
    validate(summary,layers[16],len(layers[16][0]))
    return layers[16][0]


def column(events,key,dtype=torch.double):
    parse = int if dtype==torch.long else float
    return torch.tensor([parse(r[key]) for r in events],dtype=dtype)


def replay(net,x,direction,pair,radius):
    score = net.moe.gate(encode(net,x))
    gap = score.amax(1,keepdim=True)-score.gather(1,pair)
    if not torch.isfinite(gap).all() or gap.max()>2.e-8:
        raise ValueError('Archived visible root is no longer a prior tie')
    y,dy = branches(net,x,pair,direction)
    left,right = ((y-x[:,None]).norm(dim=2)/radius).T
    return dict(left=left,right=right,tie_side=torch.maximum(left,right),
                tie_gap=(y[:,0]-y[:,1]).norm(dim=1)/radius,
                velocity_gap=(dy[:,0]-dy[:,1]).norm(dim=1),
                velocity_error=(dy-direction[:,None]).norm(dim=2).amax(1))


def verify(events,values):
    for field,v in values.items():
        torch.testing.assert_close(v,column(events,field),rtol=TOL,atol=TOL)
    if not torch.equal(values['tie_side']>.05,column(events,'tie_side')>.05):
        raise ValueError('Threshold crossing changed in replay')


def summarize(events,active,values):
    """The two reference arms and all variants share the same active-side strata."""
    owners = torch.stack([column(events,k,torch.long) for k in ('src','dst')],1)
    sides = active[owners].sum(1)
    visible = column(events,'third',torch.long)==-1
    counts = sides[visible]
    valid = [r for r in events if int(r['third'])==-1]
    before = values['base']
    anchor = values['anchor']
    summary,cases = [],[]
    for arm,v in values.items():
        for name in ('all',0,1,2):
            mask = (counts==name) if name!='all' else torch.ones_like(counts,dtype=torch.bool)
            ignored = ~visible if name=='all' else (~visible)&(sides==name)
            row = dict(update=arm,sides=name,valid=int(mask.sum()),interrupted=int(ignored.sum()))
            row['switches'] = row['valid']+row['interrupted']
            failed = v['tie_side']>.05
            row['tie_fail'] = int((failed&mask).sum())
            for label,ref in [('',before),('anchor_',anchor)]:
                old = ref['tie_side']>.05
                row[label+'rescued'] = int((mask&old&~failed).sum())
                row[label+'damaged'] = int((mask&~old&failed).sum())
            row['anchor_velocity_gap_worse'] = int((mask&(v['velocity_gap']>anchor['velocity_gap']+TOL)).sum())
            for f in METRICS:
                row[f+'_worse'] = int(((v[f]>before[f]+TOL)&mask).sum())
                if not row['valid']:
                    continue
                subset = v[f][mask]
                i = int(torch.where(mask)[0][subset.argmax()])
                root = valid[i]
                row[f+'_max'] = float(subset.max())
                row[f+'_p95'] = float(torch.quantile(subset,.95))
                row[f+'_id'] = root['id']
                cases.append(dict(update=arm,sides=name,criterion=f,
                    **{k:root[k] for k in SITE},src_active=int(active[int(root['src'])]),
                    dst_active=int(active[int(root['dst'])]),base=float(before[f][i]),
                    anchor=float(anchor[f][i]),**{k:float(a[i]) for k,a in v.items()}))
            summary.append(row)
    return summary,cases


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    if (name,mode)!=('lorenz','diffusion'):
        raise ValueError('Only the archived Lorenz diffusion runs have paired roots')
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/stem
    if dest.exists():
        raise FileExistsError(dest)
    ds = source(name,data_seed)
    train = ds.high.contiguous()
    x = train.double()
    radius = float((x-x.mean(0)).square().sum(1).mean().sqrt())
    base = restore(args,'base')
    parents = lineage(base.moe.gate,len(base.moe.experts)).tolist()
    heads = rows(OUT/'spanTransfer'/stem/'training.csv')
    training = digest(train)
    if ([int(r['expert']) for r in heads]!=list(range(len(parents))) or
            any(r['stem']!=stem or r['observations']!=training for r in heads)):
        raise ValueError('Different set of adjusted charts')
    active = torch.tensor([int(r['rounds'])>0 for r in heads])
    tracks = Tracks(ds,FRESH)
    meta = dict(name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial,stem=stem,
                test_seed=FRESH,observations=digest(tracks.original))
    events,control = [archive(OUT/tag0/stem,meta,parents,radius) for tag0 in ('spanFlow','spanApply')]
    if len(events)!=len(control) or any(a[k]!=b[k] for a,b in zip(events,control) for k in SITE):
        raise ValueError('Original root identities changed')
    roots = [r for r in events if int(r['third'])==-1]
    x,v = tracks.at(column(roots,'path',torch.long),column(roots,'frame'),True)
    speed = v.norm(dim=1)
    torch.testing.assert_close(speed,column(roots,'speed'),atol=TOL,rtol=TOL)
    pair = torch.stack([column(roots,k,torch.long) for k in ('src','dst')],1)
    unchanged = ~active[pair].any(1)
    values = {}
    from slope_run import comparison
    for arm in (('base','anchor',*comparison(data_seed)) if tag=='slopeJFixed' else ARMS):
        net = base if arm=='base' or not active.any() else restore(args,arm)
        values[arm] = replay(net,x,v/speed[:,None],pair,radius)
        for f,y in values[arm].items():
            torch.testing.assert_close(y[unchanged],values['base'][f][unchanged],rtol=TOL,atol=TOL)
    verify(roots,values['base'])
    verify([r for r in control if int(r['third'])==-1],values['anchor'])
    summary,cases = summarize(events,active,values)
    header = dict(**meta,arm='prior',grid=16,active=int(active.sum()),k=len(active),
                  roots=digest(torch.stack([column(roots,k) for k in SITE],1)))
    dest.mkdir(parents=True,exist_ok=False)
    table(dest/'cases.csv',[dict(**header,**r) for r in cases])
    table(dest/'summary.csv',[dict(**header,**r) for r in summary])


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
