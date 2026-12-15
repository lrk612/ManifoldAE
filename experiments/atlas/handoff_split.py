"""A binary refinement of a chart preserves its total Soft probability."""
import copy

import torch
from torch import nn
from torch.nn import functional as F


MODES = ('base','route','axis','contrast','flow')
PEAK = ('peak','center','narrow')


class Refined(nn.Module):
    def __init__(self,gate,charts,weight,bias):
        super().__init__()
        self.parent = gate
        self.register_buffer('charts',charts)
        self.register_buffer('weight',weight)
        self.register_buffer('bias',bias)

    def forward(self,h):
        s = self.parent(h)
        value = F.linear(h,self.weight,self.bias)
        src = s.index_select(1,self.charts)
        stay = s.index_copy(1,self.charts,src+F.logsigmoid(-value))
        return torch.cat([stay,src+F.logsigmoid(value)],1)


class MaxRefined(Refined):
    """The larger child logit equals its parent, preserving every parent margin."""
    def forward(self,h):
        s = self.parent(h)
        value = F.linear(h,self.weight,self.bias)
        if hasattr(self,'gain'):
            value = value*self.gain
        if hasattr(self,'width'):
            value = value*self.width(h)
        src = s.index_select(1,self.charts)
        stay = s.index_copy(1,self.charts,src-F.relu(value))
        return torch.cat([stay,src-F.relu(-value)],1)


def clone(net,charts,weight,bias,peak=False):
    if (len(charts)!=len(charts.unique()) or len(charts)!=len(weight) or
            len(weight)!=len(bias) or min(charts)<0 or max(charts)>=net.moe.n_experts):
        raise ValueError('Invalid child labels or plane sizes.')
    net = copy.deepcopy(net)
    moe = net.moe
    gate = MaxRefined if peak else Refined
    moe.gate = gate(moe.gate,charts,weight,bias)
    for k in charts.tolist():
        moe.experts.append(copy.deepcopy(moe.experts[k]))
    moe.n_experts = len(moe.experts)
    return net.eval()


def mapping(model):
    gate = model.moe.gate
    device = next(model.parameters()).device
    if isinstance(gate,Refined):
        return torch.cat([torch.arange(model.moe.n_experts-len(gate.charts),device=device),
                          gate.charts])
    return torch.arange(model.moe.n_experts,device=device)


def scatter(q):
    return q.T@q/max(len(q),1)


def leading(a):
    return torch.linalg.eigh(a).eigenvectors[:,-1]


def direction(h,delta,step,mode):
    """Maximize contrast across collisions, optionally penalizing motion along a trajectory."""
    if mode=='axis':
        return leading(scatter(h-h.mean(0)))
    if mode=='contrast':
        return leading(scatter(delta))
    if mode!='flow':
        raise ValueError('Unknown split rule.')
    gram = scatter(step)
    return ratio(delta,gram)


def ratio(delta,gram,*,ridge=None):
    if ridge is None:
        ridge = (.01*gram.diag().mean()).clamp_min(1.e-12)
    L = torch.linalg.cholesky(gram+ridge*torch.eye(len(gram),device=gram.device,dtype=gram.dtype))
    q = torch.linalg.solve_triangular(L,delta.T,upper=False).T
    w = torch.linalg.solve_triangular(L.T,leading(scatter(q))[:,None],upper=True)
    return F.normalize(w[:,0],dim=0)


def centered(h,roots,step):
    """Favor long projected chords whose midpoints lie near a common plane."""
    mid = roots.mean(1)
    delta = roots[:,0]-roots[:,1]
    gram = scatter(mid-mid.mean(0))+scatter(step)+.01*scatter(h-h.mean(0))
    return ratio(delta,gram)


def cut(h,roots,step,mode,*,axis=None):
    if axis is not None:
        a = axis
    elif mode in ('center','narrow'):
        a = centered(h,roots,step)
    else:
        a = direction(h,roots[:,0]-roots[:,1],step,'contrast' if mode=='peak' else mode)
    score = h@a
    grid = torch.linspace(.05,.95,37,device=h.device,dtype=h.dtype)
    thresholds = score.quantile(grid)
    # Only the narrow control changes the band calibration, after selecting the cut.
    offsets = (score[:,None]-thresholds).abs()
    scale = offsets.quantile(.1,dim=0).clamp_min(1.e-7)
    b = .5/scale
    gap = ((roots@a)[:,:,None]-thresholds)*b
    separates = (gap.amin(1)<-.5)&(gap.amax(1)>.5)
    # Choose the most balanced cut among those separating the most pairs.
    i = 18 if mode=='axis' else (separates.sum(0)-(grid-.5).abs()).argmax()
    if mode=='narrow':
        b[i] = .5/offsets[:,i].quantile(.025).clamp_min(1.e-7)
        z = ((roots@a)-thresholds[i])*b[i]
        separates[:,i] = (z.amin(1)<-.5)&(z.amax(1)>.5)
    return a*b[i],-thresholds[i]*b[i],dict(quantile=float(grid[i]),n=len(roots),
                                        separated=int(separates[:,i].sum()))


def split(net,h,ids,roots,k,mode):
    s = net.moe.gate(h)
    charts = k.unique()
    w,b,stats = [],[],[]
    for label in charts.tolist():
        live = s.amax(1)-s[:,label]<.5
        left = ids[live[ids]&live[ids+1]]
        if int(live.sum())<8 or not len(left):
            raise ValueError('Insufficient training observations inside chart.')
        a,t,row = cut(h[live],roots[k==label],h[left+1]-h[left],mode)
        w.append(a)
        b.append(t)
        stats.append(dict(tag=mode,chart=label,frames=int(live.sum()),edges=len(left),**row))
    return clone(net,charts,torch.stack(w),torch.stack(b),peak=mode in PEAK),stats
