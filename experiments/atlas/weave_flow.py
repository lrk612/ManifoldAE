"""Independent Lorenz trajectories and physical switches of each fitted gate."""
from copy import deepcopy
import torch

from basin_fit import arguments,key
from chord_draw import timed_weights
from echo_gate import Echo,cycle
from report import table
from slope_dense import cached,Dense,brackets
from span_flow import OUT,digest,encode,inspect,lineage,summarize,ties


TEST = 451199
FIELDS = ('tie_gap','tie_side','velocity_gap','velocity_error')


def predictions(net,h,w):
    prior = net.moe.gate(h)
    delta,y = cycle(net.autoencoder,net.moe.experts,h)
    return prior,(delta@w).norm(dim=-1),y


class Checked:
    """The installed gate drives every decision, including each bisection iteration."""
    def __init__(self,net,w,scale,theta):
        from weave_fit import Gate,scores
        self.net,self.w,self.theta,self.score = net,w,theta,scores
        self.gate = Gate(net,w,scale,theta).to(w).eval()
        self.error = w.new_zeros(2)
        self.disagree = w.new_zeros((),dtype=torch.long)
        self.count = [0,0]

    def __call__(self,h,reference=None):
        stage = int(reference is None)
        if reference is None:
            prior,risk,_ = predictions(self.net,h,self.w)
        else:
            prior,risk = reference
        expected = self.score(prior,risk,self.theta)
        actual = self.gate(h)
        self.error[stage] = torch.maximum(self.error[stage],(actual-expected).abs().max())
        if not stage:
            # At a root the winners deliberately tie. Require exact owner and
            # candidate agreement only on the physical and original frame grids.
            a,i = actual.max(1,keepdim=True)
            b,j = expected.max(1,keepdim=True)
            self.disagree += (i!=j).sum()+((a-actual<.5)!=(b-expected<.5)).sum()
        self.count[stage] += len(h)
        return actual

    def audit(self,n,roots):
        if (self.count!=[n,39*roots] or int(self.disagree) or
                not float(self.error.max())<=1.e-8):
            raise ValueError(('Metric dispatch mismatch',self.count,self.error.tolist()))
        return dict(gate_delta=float(self.error[0]),root_delta=float(self.error[1]),
                    gate_checked=self.count[0],root_checked=self.count[1])


def grids(net,gates,tracks,native,w,radius):
    """Share only the reference risk and expert predictions across policies."""
    x = tracks.original.flatten(0,1).to(w)
    projection = tracks.projection.to(w)
    k = len(net.moe.experts)
    points = native.flatten(0,1)
    err = w.new_empty((len(points),k))
    result = {}
    for label in gates:
        result[label] = w.new_empty(err.shape),x.new_empty(len(x),dtype=torch.long),x.new_zeros(2)
    for original,source in [(True,x),(False,points.to(w))]:
        for i in range(0,len(source),1024):
            part = slice(i,i+1024)
            p = source[part] if original else source[part]@projection
            h = encode(net,p)
            prior,risk,y = predictions(net,h,w)
            if not original:
                err[part] = (y-p[:,None]).norm(dim=2)/radius
            for label,gate in gates.items():
                s = gate(h,(prior,risk))
                dense,old,loss = result[label]
                if original:
                    winner = s.argmax(1)
                    old[part] = winner
                    g = timed_weights(s,p.new_full((len(p),1),.99))
                    soft = (g[:,:,None]*y).sum(1)
                    hard = y[torch.arange(len(p),device=p.device),winner]
                    loss += (torch.stack((soft,hard))-p).square().sum((1,2))
                else:
                    dense[part] = s
    if not torch.isfinite(err).all():
        raise ArithmeticError('Nonfinite expert error')
    return result,err.reshape(*native.shape[:2],k)


def root_hash(records,ids):
    fields = ('path','lo16','hi16','frame','src','dst','third')
    positions = [[records[i][k] for k in fields] for i in ids.tolist()]
    return digest(torch.tensor(positions,dtype=torch.double))


@torch.no_grad()
def evaluate(net,ds,w,scale,radius,params,device='cuda'):
    from weave_fit import POLICIES
    if isinstance(net.moe.gate,Echo) or set(params)!=set(POLICIES) or POLICIES[0]!='metric':
        raise ValueError('Expected an unmodified prior and every fitted gate')
    model = deepcopy(net).to(device=device,dtype=torch.double).eval().requires_grad_(False)
    w,scale = [torch.as_tensor(x,dtype=torch.double,device=device) for x in (w,scale)]
    radius = float(radius)
    parents = lineage(model.moe.gate,len(model.moe.experts)).to(device)
    tracks,native,states = cached(ds,TEST)
    solution = Dense(tracks,device)
    gates = {p:Checked(model,w,scale,params[p].to(w)) for p in POLICIES}
    data,err = grids(model,gates,tracks,native,w,radius)
    metadata = dict(test_seed=TEST,trajectory=digest(tracks.original),states=states,
                    observations=digest(ds.high),weight=digest(w),radius=radius,k=len(parents),
                    parents=' '.join(map(str,parents.tolist())))
    summary,cases,reference = [],[],{}
    for label,gate in gates.items():
        scores,old,loss = data.pop(label)
        scores = scores.view_as(err)
        win = scores.argmax(2)
        rounding = int((win[:,::16].flatten()!=old).sum())
        soft,hard = ((loss/len(old)).sqrt()/radius).tolist()
        items,layers,_ = brackets(win.cpu())
        records = ties(model,solution,gate,parents,radius,items.to(device))
        checks = gate.audit(win.numel()+len(old),len(records))
        beta,alpha,multiplier = gate.theta.tolist()
        for grid,(ids,detail) in layers.items():
            stride = 16//grid
            row,owner,failed = inspect(scores[:,::stride],err[:,::stride],parents)
            if row['switches']!=len(ids):
                raise ValueError('Incomplete brackets')
            if label=='metric':
                reference[grid] = owner,failed
            original,prior_bad = reference[grid]
            info = dict(**metadata,policy=label,beta=beta,alpha=alpha,multiplier=multiplier,
                        grid=grid,root_hash=root_hash(records,ids))
            row.update(**info,**detail,**checks,**summarize(records,ids),rounding_changes=rounding,
                       changed=int((owner!=original).sum()),rescued=int((prior_bad&~failed).sum()),
                       damaged=int((~prior_bad&failed).sum()),soft=soft if grid==1 else None,
                       hard=hard if grid==1 else None)
            summary.append(row)
            for field in FIELDS:
                if row['valid']:
                    i = row[field+'_id']
                    cases.append(dict(**info,id=i,criterion=field,**records[i]))
        print(label,summary[-1]['switches'],summary[-1]['tie_fail'],flush=True)
    return summary,cases


def run(tag,name,data_seed,seed,mode,trial,device='cuda'):
    from weave_fit import prepare
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/stem
    if name!='lorenz' or dest.exists():
        raise ValueError(('Expected a new Lorenz evaluation',dest))
    ds,net,w,scale,radius,params = prepare(args)
    summary,cases = evaluate(net,ds,w,scale,radius,params,device)
    meta = dict(stem=stem,name=name,data_seed=data_seed,seed=seed,phase=mode,trial=trial)
    dest.mkdir(parents=True,exist_ok=False)
    if cases:
        table(dest/'cases.csv',[dict(**meta,**v) for v in cases])
    table(dest/'summary.csv',[dict(**meta,**v) for v in summary])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
