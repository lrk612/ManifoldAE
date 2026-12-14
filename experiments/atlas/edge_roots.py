"""Mine fresh planar intersections after moving the coordinates and match them in time."""
import math
import torch

from arc_orbit import evaluate_orbits
from arc_search import collect,pack,positions,tracks
from edge_eval import config,setup
from edge_match import match
from latent_probe import normalize
from report import table
from spatial_fit import margins
from verify import encode


def screen(net,packed,x,unit,cfg,ds,split):
    """Run geometric search independently, even if the gate is identical."""
    cache,rows = collect(net,x,packed,unit,cfg.parts,cfg.buffer)
    cache = [(p.to(packed[1]),t.to(x)) for p,t in cache]
    orbit = cfg.name=='lorenz' and not cfg.train
    if orbit:
        cache,logs,points = evaluate_orbits(net,packed,cache,ds,split,unit)
        for r,s in zip(rows,logs):
            if s['roots'] and not (s['code_gap_max']<1.e-10 and s['decoded_max']<1.e-8):
                raise ValueError('Unresolved orbit.')
    else:
        points = [positions(packed[2],a,t) if len(a) else x[:0] for a,t in cache]
    result = []
    for k,((a,t),p,r) in enumerate(zip(cache,points,rows)):
        if not len(a):
            use = a.new_zeros(0,dtype=torch.bool)
            top = use
        else:
            m = margins(net,encode(net,p))[:,k].view(-1,2)
            use,top = (m>0).all(1),(m==.5).all(1)
        info = dict(starts=r['starts'],hermite=r['roots'],verified=len(a),
                    inside=int(use.sum()),owned=int(top.sum()))
        if not orbit and (r['inside']!=info['inside'] or r['owned']!=info['owned']):
            raise ValueError('Inconsistent intersection domain.')
        result.append((a[use],t[use],p.view(-1,2,x.size(1))[use],info))
    return result


def compare(ids,original,updated):
    """Do not presume identity of roots. Report two independent matching radii."""
    result = {}
    for tol,label in [(.5,'half'),(2.,'two')]:
        i,j,d = match(ids,original,updated,tol)
        same = (original[0][i]==updated[0][j]).all(1)
        result[label] = len(i)
        result[label+'_new_edge'] = int((~same).sum())
        result[label+'_shift'] = float(d.sum())
        result[label+'_still'] = int((d<=1.e-6).sum())
    return result


@torch.no_grad()
def audit(cfg,folder,bank,x,scale,ds,splits):
    if cfg.parts<1 or cfg.buffer<0 or not math.isfinite(cfg.buffer):
        raise ValueError('Invalid search parameters.')
    unit = scale/math.sqrt(x.size(1))
    base = bank['base']
    train = encode(base,x.double())
    support = margins(base,train)>0
    rows = []
    for split,v in splits:
        packed = pack([a.double() for a in v])
        for tag,net in bank.items():
            found = screen(net,packed,x.double(),unit,cfg,ds,split)
            if tag=='base':
                reference = found
            log = []
            for k,((pair,t,p,ref),(b,u,q,now)) in enumerate(zip(reference,found)):
                if len(pair):
                    take = support[:,k]
                    enc = base.moe.experts[k].encoder
                    _,W = normalize(x.double()[take],enc(train[take]))
                    h = encode(net,p.flatten(0,1))
                    z = net.moe.experts[k].encoder(h).view(-1,2,2)
                    gap = ((z[:,0]-z[:,1])@W).norm(dim=1)*unit
                    dist = (p[:,0]-p[:,1]).norm(dim=1)*unit
                    if not (torch.isfinite(gap).all() and (dist>1.e-5).all()):
                        raise ValueError('Invalid crossing.')
                else:
                    gap = dist = x.new_empty(0)
                drift = compare(packed[1],(pair,t),(b,u))
                log.append(dict(split=split,tag=tag,expert=k,parts=cfg.parts,buffer=cfg.buffer,
                                n=len(pair),**now,**drift,pushed=int((gap>1.e-7).sum()),
                                separated=int((gap>=.1*dist).sum()),gap=float(gap.sum())))
            rows.extend(log)
            print(split,tag,*[sum(r[f] for r in log) for f in
                  ('n','pushed','separated','half','two','inside','owned')],flush=True)
    table(folder/'roots.csv',rows)


@torch.no_grad()
def run(cfg):
    folder,bank,x,scale,_,ds = setup(cfg)
    audit(cfg,folder,bank,x,scale,ds,tracks(cfg,x,ds))


if __name__=='__main__':
    run(config())
