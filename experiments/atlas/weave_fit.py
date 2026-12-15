"""Fit two shared coefficients from training observations. No trajectories or meshes."""
import torch
from scipy.optimize import minimize

from echo_gate import Echo,cycle,fit,penalty
from echo_probe import diagnose
from report import HERE,rows
from slope_fit import key,neighbors,restore,source
from slope_gate import calibrate


POLICIES = ('metric','gain','tilt','relative','graph','wide','full')


def small(r):
    # Smooth through r=.025 and bounded at distant charts.
    square = r.square()
    return 4.*square/(square+.05**2)


def cost(risk,theta):
    return theta[0]*penalty(risk)+theta[1]*small(risk)


def scores(prior,risk,theta):
    return theta[2]*(prior-cost(risk,theta))


class Gate(Echo):
    def __init__(self,net,w,scale,theta):
        super().__init__(net,w,scale,'metric')
        self.register_buffer('theta',theta.detach().clone())

    def forward(self,h):
        if len(h)>1024:
            return torch.cat([self(b) for b in h.split(1024)])
        delta,_ = cycle(self.base,self.branches,h)
        return scores(self.prior(h),(delta@self.weight).norm(dim=-1),self.theta)


def gap(s):
    a,b = s.topk(2,1).values.T
    return a-b


def widen(old,new):
    """Smallest decrease in precision restoring the old training overlap count."""
    count = int((gap(old)<.5).sum())
    if not count:
        return 1.
    cutoff = float(gap(new).kthvalue(count).values)
    return 1. if cutoff<.5 else .5*(1.-1.e-10)/cutoff


def stiffness(graph,posterior,features):
    # Cost differences matter only between competing charts. Group offsets
    # common to all experts leave the gate unchanged and have zero energy.
    if graph is None:
        return features.new_zeros(2,2)
    a,b,_ = graph
    weights = (posterior[a]*posterior[b]).sqrt()
    increment = features[a]-features[b]
    center = (weights[:,:,None]*increment).sum(1)/weights.sum(1,keepdim=True).clamp_min(1.e-30)
    delta = ((increment-center[:,None])*weights.sqrt()[:,:,None]).flatten(0,1)
    return (len(features)/len(a))*(delta.T@delta)


def optimize(old,features,target,reg):
    # Strictly convex cross entropy plus a positive quadratic form.
    def loss(v):
        delta = torch.from_numpy(v)
        s = old-features@delta
        g = ((target-s.softmax(1))[:,:,None]*features).sum((0,1))+reg@delta
        value = -(target*s.log_softmax(1)).sum()+.5*delta@(reg@delta)
        return float(value),g.numpy()
    initial = old.new_zeros(len(reg)).numpy()
    sol = minimize(loss,initial,jac=True,method='L-BFGS-B',bounds=[(0,None)]*len(reg),
                   options={'ftol':1.e-13,'gtol':1.e-9,'maxiter':100,'maxls':40})
    if not sol.success or not sol.fun<=loss(initial)[0]+1.e-8:
        raise ArithmeticError(sol.message)
    return sol.x.tolist()


@torch.no_grad()
def learn(x,prior,risk,error):
    if (prior.ndim!=2 or len(prior)!=len(x) or prior.size(1)<2 or
            any(t.shape!=prior.shape or not torch.isfinite(t).all() for t in (risk,error,prior))
            or (risk<0).any() or (error<0).any()):
        raise ValueError('Invalid calibration data')
    prior,risk,error = [t.double().cpu() for t in (prior,risk,error)]
    old = prior-penalty(risk)
    # Exponential tilt by excess squared error relative to the best alternative.
    target = (old-(error/.0125).square()).softmax(1)
    features = torch.stack((penalty(risk),small(risk)),2)
    ridge = torch.eye(2,dtype=old.dtype)
    local = stiffness(neighbors(x.cpu()),old.softmax(1),features)
    alpha = calibrate(prior,risk,error)['beta']
    b, = optimize(old,features[:,:,:1],target,ridge[:1,:1])
    values = dict(metric=[1.,0.,1.],gain=[alpha,0.,1.],tilt=[1.+b,0.,1.])
    for name,reg in [('relative',ridge),('graph',ridge+local)]:
        b,a = optimize(old,features,target,reg)
        values[name] = [1.+b,a,1.]
    for name,parent in [('wide','relative'),('full','graph')]:
        b,a,_ = values[parent]
        values[name] = [b,a,widen(old,scores(prior,risk,values[parent]))]
    return {k:old.new_tensor(values[k]) for k in POLICIES}


@torch.no_grad()
def prepare(args):
    # Checkpoint selection is fixed before calibration, including unchanged charts.
    record, = [v for v in rows(HERE/'results/echo_merge_branches.csv') if v['stem']==key(*args)]
    ds = source(*args[:2])
    net = restore(args,'firm' if int(record['changed']) else 'base').eval().requires_grad_(False)
    x = ds.high.contiguous().double()
    w,scale,radius = fit(net,x)
    prior,_,error,_,risk = diagnose(net,x,w,scale,radius)
    return ds,net,w,scale,radius,learn(x,prior,risk,error)
