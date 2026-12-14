"""Choose one receiver per arc pair, with or without agreement on shared frames."""
import numpy as np
import torch

from rank_margin import conflicts


def options(scores,errors,owner):
    """Try both orientations, keeping one side with its original owner."""
    if (scores.ndim!=4 or scores.shape!=errors.shape or scores.shape[1:3]!=(2,3)
            or owner.shape!=(len(scores),) or (scores.argmax(-1)!=owner[:,None,None]).any()):
        raise ValueError('All six samples must have the same initial owner.')
    base = owner[:,None,None,None]
    delta = scores-scores.gather(3,base.expand(-1,2,3,1))
    contrast = delta.amin(2)-delta.amax(2).flip(1)
    err = errors.amax(2)
    stay = err.gather(2,owner[:,None,None].expand(-1,2,1)).flip(1)
    ok = (err<=.05)&(stay<=.05)
    ok.scatter_(2,owner[:,None,None].expand(-1,2,1),False)
    cost = -delta.amin(2)+(1.1-contrast).relu()+err/.05
    return cost.masked_fill(~ok,torch.inf),contrast


def greedy(vertices,owner,cost):
    """Feasible packing, not a maximum. An edge also binds its right endpoint."""
    if (vertices.shape!=(len(cost),2) or cost.ndim!=3 or cost.size(1)!=2
            or owner.shape!=(len(cost),) or (vertices<0).any()
            or ((vertices[:,0]-vertices[:,1]).abs()<=1).any()):
        raise ValueError('Invalid pair or shared vertex within a pair.')
    s = cost.detach().cpu().numpy().ravel()
    w = vertices.cpu().numpy()
    k = owner.cpu().numpy()
    chosen = np.full(len(w),-1,dtype=np.int64)
    label = {}
    K = cost.size(2)
    for t in np.argsort(s,kind='stable'):
        if not np.isfinite(s[t]):
            break
        p,option = divmod(int(t),2*K)
        if chosen[p]>=0:
            continue
        side,j = divmod(option,K)
        a,b = w[p,side],w[p,1-side]
        if j==k[p]:
            raise ValueError('A receiver must differ from the initial owner.')
        if (label.get(a,j)==label.get(a+1,j)==j and
                label.get(b,k[p])==label.get(b+1,k[p])==k[p]):
            chosen[p] = option
            label[a] = label[a+1] = j
            label[b] = label[b+1] = k[p]
    return torch.from_numpy(chosen).to(cost.device)


def plans(bank,ix,ids,score,error):
    pair,k = bank['pair'][ix],bank['k'][ix]
    vertices = ids[pair]
    cost,contrast = options(score[pair],error[pair],k)
    flat = cost.flatten(1)
    feasible = flat.isfinite().any(1)
    best = flat.argmin(1).masked_fill(~feasible,-1)
    shared = greedy(vertices,k,cost)
    candidates = {'original':bank['j'][ix],'free':best,
                  'matched':best.masked_fill(shared<0,-1),'consistent':shared}
    summary,assign = [],{}
    for tag,choice in candidates.items():
        a = torch.where(choice>=0)[0]
        side = choice[a]//cost.size(-1)
        v = dict(index=a,pair=torch.where(side[:,None].bool(),pair[a].flip(1),pair[a]),
                 j=choice[a]%cost.size(-1),k=k[a])
        labels = torch.stack((v['j'],v['k']),1)
        affected,upper = conflicts(ids[v['pair']],labels)
        if tag=='consistent' and affected:
            raise ArithmeticError('Contradictory endpoint labels.')
        c = contrast.flatten(1)[a,choice[a]]
        ok = flat[a,choice[a]].isfinite()
        summary.append(dict(tag=tag,total=len(k),feasible=int(feasible.sum()),
                            can_offset=int(((contrast>1)&cost.isfinite()).any((1,2)).sum()),
                            n=len(a),ready=int(ok.sum()),affected=affected,upper=upper,
                            flips=int((choice[a]>=cost.size(-1)).sum()),
                            changed=int((choice[a]!=bank['j'][ix][a]).sum()),
                            ordered=int((c>0).sum()),contrast=int((c>1).sum())))
        assign[tag] = v
    return summary,assign
