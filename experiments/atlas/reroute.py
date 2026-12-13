"""Change only the gate, using admissible training domains of a fixed decoder."""
import argparse
import copy

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import torch
from torch.nn import functional as F

from pilot import OUT, SYSTEMS, prepare, load, save_state
from admission import audit
from verify import encode
from optimization import optimize
from prior import graph
from report import table


def compatible(x,errors,owner,tol=.05,nn=40):
    """Keep a connected, conflict-free subset of each pointwise feasible set."""
    adj,_ = graph(x,nn)
    keep = np.zeros(errors.shape[:2],bool)
    for k,r in enumerate(errors.transpose(1,0,2)):
        err = np.linalg.norm(r,axis=1)
        ids = np.flatnonzero(err<=tol)
        if not len(ids):
            continue
        # If ||r_i||,||r_j|| <= tol, no conflict can occur beyond 2*tol.
        pts = x[ids]
        a,b = cKDTree(pts).query_pairs(2*tol,output_type='ndarray').T
        dist = np.linalg.norm(pts[a]-pts[b],axis=1)
        bad = (dist>1.e-12)&(np.linalg.norm(r[ids[a]]-r[ids[b]],axis=1)>=dist)
        clash = csr_matrix((np.ones(bad.sum(),bool),(a[bad],b[bad])),shape=(len(ids),)*2)
        clash = clash.maximum(clash.T)
        valid = np.ones(len(ids),bool)
        for i in np.lexsort((err[ids],owner[ids]!=k,np.diff(clash.indptr))):
            if valid[i]:
                valid[clash.indices[clash.indptr[i]:clash.indptr[i+1]]] = False
        selected = ids[valid]
        _,labels = connected_components(adj[selected][:,selected])
        weights = 1+(owner[selected]==k)*len(x)
        primary = np.bincount(labels,weights=weights).argmax()
        keep[selected[labels==primary],k] = True
    return keep


def neighborhood_targets(good,edges):
    """Require each selected expert to cover the closed one-hop neighborhood."""
    a,b = edges
    failures = (~good).to(torch.int32)
    missing = failures.clone()
    missing.index_add_(0,a,failures[b])
    missing.index_add_(0,b,failures[a])
    return missing==0


def exclude_invalid(scores,allowed,margin=.5):
    """No ineligible expert should enter the candidate set, including runners-up."""
    best = scores.masked_fill(~allowed,-torch.inf).amax(1)
    bad = scores.masked_fill(allowed,-torch.inf).amax(1)
    # If no expert can reconstruct this point, the gate alone cannot help.
    return torch.where(allowed.any(1),F.relu(bad-best+margin),0.).mean()


def fit(net,x,ts,cfg):
    torch.manual_seed(cfg.seed)
    net.requires_grad_(False)
    h = encode(net,x)
    gate = net.moe.gate
    old = copy.deepcopy(gate)
    logits = old(h)
    radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
    diff = torch.stack([net.autoencoder.decode(e(h)[0])-x for e in net.moe.experts],1)/radius
    ok = diff.norm(dim=2)<=.05
    if cfg.connected:
        mask = compatible((x/radius).cpu().double().numpy(),diff.cpu().double().numpy(),
                          logits.argmax(1).cpu().numpy())
        ok = torch.from_numpy(mask).to(x.device)
    if cfg.neighbors:
        adj,_ = graph(x.cpu().numpy(),cfg.neighbors)
        a,b = adj.nonzero()
        edges = torch.as_tensor(np.stack([a[a<b],b[a<b]]),device=x.device,dtype=torch.long)
        common = neighborhood_targets(ok,edges)
        # Keep pointwise supervision wherever no common choice exists.
        ok = torch.where(common.any(1,keepdim=True),common,ok)
    admissible = ok.any(1)
    # Do not invent a correct target where no expert passes.
    ok[~admissible] = True
    goal = logits.masked_fill(~ok,-torch.inf).softmax(1)
    needs = torch.where(((logits.amax(1,keepdim=True)-logits<.5)&~ok).any(1))[0]
    info = dict(uncovered=int((~admissible).sum()),violations=len(needs))
    if not len(needs):
        return info
    gate.requires_grad_(True)
    lr = .0005
    opt = torch.optim.Adam(gate.parameters(),lr=x.new_tensor(lr),fused=True,capturable=x.is_cuda)
    b = cfg.batch//2

    def step():
        opt.zero_grad(set_to_none=True)
        a = torch.randint(len(x),(b,),device=x.device)
        ids = torch.cat((a,needs[torch.randint(len(needs),(b,),device=x.device)]))
        t = ts+(.99-ts)*torch.rand((b,1),device=x.device)
        z = net.autoencoder.encode(t*x[a]+(1-t)*torch.randn_like(x[a]),t)
        scores,pred = gate(torch.cat((h[ids],z))).split([2*b,b])
        clean = F.kl_div(scores.log_softmax(1),goal[ids],reduction='batchmean')
        noisy = F.kl_div(pred.log_softmax(1),old(z).softmax(1),reduction='batchmean')
        margin = exclude_invalid(scores,ok[ids]) if cfg.protect else 0.
        (clean+noisy+margin).backward()
        opt.step()
        return torch.stack((clean,noisy)).detach()

    optimize(step,opt,[lr],cfg.steps,'gate',floor=.01)
    return info


def run(cfg):
    folder = OUT/cfg.tag
    folder.mkdir(parents=True,exist_ok=True)
    name = cfg.name
    dest = folder/f'{name}.pth'
    if dest.exists():
        raise FileExistsError(dest)
    state = torch.load(OUT/cfg.source/f'{name}.pth',weights_only=True,map_location='cpu')
    if 'model' not in state or 'adapter' in state:
        raise ValueError('Gate fitting requires a chart checkpoint before noise calibration.')
    seed = state.get('data_seed',1)
    net = load(name,cfg.source,cfg.device)
    _,x,_,ts,_ = prepare(name,seed)
    info = fit(net,x.to(cfg.device),ts,cfg)
    state.update(model=net.state_dict(),reroute=vars(cfg))
    save_state(dest,state)
    checks = audit(net.cpu().double(),x.double(),SYSTEMS[name][0])
    table(folder/f'audit_{name}.csv',[dict(name=name,tag=cfg.tag,source=cfg.source,
          connected=int(cfg.connected),**info,**r) for r in checks])
    print(name,info,'admitted',sum(r['accepted'] for r in checks),len(checks),flush=True)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('source')
    parser.add_argument('name',choices=SYSTEMS)
    parser.add_argument('--connected',action='store_true')
    parser.add_argument('--protect',action='store_true',help='Separate invalid candidates by 0.5 logit units.')
    parser.add_argument('--neighbors',type=int,default=0,help='Require a usable decoder at both ends of training edges.')
    parser.add_argument('--device',default='cuda')
    parser.add_argument('--seed',type=int,default=1)
    parser.add_argument('--steps',type=int,default=3000)
    parser.add_argument('--batch',type=int,default=256)
    torch.set_num_threads(1)
    run(parser.parse_args())
