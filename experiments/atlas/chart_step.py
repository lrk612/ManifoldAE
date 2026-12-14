"""One regularized inverse step in each learned chart, with its original routing."""
import copy

import torch
from torch import nn

from cycle_metric import metric
from evidence import Evidence
from verify import encode,worst_secant


def decode_frame(expert_decoder,shared_decoder,z):
    """Return psi and D psi. Propagate tangents explicitly for inference and nested JVP."""
    y = z
    T = torch.eye(z.shape[1],device=z.device,dtype=z.dtype).expand(len(z),-1,-1)
    for layer in (*expert_decoder,*shared_decoder):
        if isinstance(layer,nn.Linear):
            T = nn.functional.linear(T.transpose(1,2),layer.weight).transpose(1,2)
        elif isinstance(layer,nn.Softplus):
            a = layer.beta*y
            T = T*torch.where(a>layer.threshold,torch.ones_like(a),a.sigmoid()).unsqueeze(-1)
        elif isinstance(layer,nn.ReLU):
            T = T*(y>0).unsqueeze(-1)
        elif isinstance(layer,nn.Unflatten):
            T = layer(T)
        elif isinstance(layer,(nn.ConvTranspose1d,nn.ConvTranspose2d)):
            # Batch tangent columns. The affine bias contributes only to y.
            v = T.movedim(-1,1)
            conv = nn.functional.conv_transpose1d if y.ndim==3 else nn.functional.conv_transpose2d
            T = conv(v.flatten(0,1),layer.weight,None,layer.stride,
                     layer.padding,layer.output_padding,layer.groups,layer.dilation)
            T = T.unflatten(0,v.shape[:2]).movedim(1,-1)
        else:
            raise TypeError(f'Unsupported decoder layer {layer}.')
        y = layer(y)
    if y.ndim==3:
        # TemporalNet.decode restores time-major order before flattening.
        y = y.transpose(1,2).flatten(1)
        T = T.transpose(1,2).flatten(1,2)
    elif y.ndim==4:
        y,T = y.flatten(1),T.flatten(1,3)
    return y,T


def step(T,r,R,extra=None):
    """Damped least squares with a smooth bound on the predicted observation change."""
    d = T.shape[-1]
    gram = T.transpose(1,2)@T
    rhs = (T.transpose(1,2)@r[:,:,None]).squeeze(-1)
    ridge = .01*gram.diagonal(dim1=1,dim2=2).mean(1)+1.e-12
    if extra is not None:
        ridge = ridge+extra
    if d==1:
        u = rhs/(gram[:,0]+ridge[:,None])
    elif d==2:
        # Avoid synchronizing the accelerator once per tiny solve.
        a,b,c = gram[:,0,0]+ridge,gram[:,0,1],gram[:,1,1]+ridge
        h,k = rhs.unbind(1)
        u = torch.stack((c*h-b*k,a*k-b*h),1)/(a*c-b*b)[:,None]
    else:
        eye = torch.eye(d,device=T.device,dtype=T.dtype)
        u = torch.linalg.solve(gram+ridge[:,None,None]*eye,rhs[:,:,None]).squeeze(-1)
    lengths = (T@u[:,:,None]).square().sum(1)
    return u*torch.rsqrt(1.+lengths/(.05*R)**2)


class InverseStep(nn.Module):
    """No access to clean observations at inference. The code remains d-dimensional."""
    def __init__(self,expert,base,scale,radius,transform,sensitivity):
        super().__init__()
        self.initial = expert.encoder
        self.decoder = expert.decoder
        self.base = base
        self.register_buffer('transform',transform)
        self.register_buffer('radius',radius)
        self.register_buffer('scale',scale)
        self.register_buffer('sensitivity',sensitivity)
        self.strength = 1.
        self.policy = 'fixed'

    def proposal(self,h,t):
        z = self.initial(h)
        # A time adapter augments only the encoder of the independent models.
        shared = getattr(self.base,'backbone',self.base)
        decoder = shared.decoder
        if hasattr(shared,'from_bottleneck'):
            decoder = (shared.from_bottleneck,nn.Unflatten(1,shared.deep_shape),*decoder)
        y,T = decode_frame(self.decoder,decoder,z)
        q = (h-self.base.encode(t*y,t))/self.scale
        r = (q@self.transform)*self.radius
        u = step(T,r,self.radius)
        if self.policy!='fixed':
            # Use either the whole predicted residual or what the linear step leaves.
            if self.policy=='after':
                r = r-(T@u[:,:,None]).squeeze(-1)
            elif self.policy!='before':
                raise ValueError('Unknown attenuation policy.')
            u = u/(1.+r.square().sum(1,keepdim=True)/(.05*self.radius)**2)
        return z,u

    def forward(self,h,t=None):
        if self.strength==0.:
            return self.initial(h)
        if t is None:
            t = h.new_full((len(h),1),.99)
        z,dz = self.proposal(h,t)
        u = ((t-.01)*(32/.98)).clamp(0.,32.)
        i = u.long().clamp_max(31)
        gain = torch.lerp(self.sensitivity[i],self.sensitivity[i+1],u-i)
        width2 = (.0125*self.scale)**2
        w = width2/(width2+(.99-t).square()*gain)
        return z+self.strength*w*dz


class Updated(nn.Module):
    def __init__(self,net,x,fit=metric):
        super().__init__()
        scale,transform = fit(net,x)
        radius = (x-x.mean(0)).square().sum(1).mean().sqrt()
        sensitivity = Evidence(net.autoencoder,x,1).sensitivity
        self.moe,self.autoencoder = net.moe,net.autoencoder
        if hasattr(net,'data_seed'):
            self.data_seed = net.data_seed
        if hasattr(net,'switch_time'):
            self.switch_time = net.switch_time
        for expert in self.moe.experts:
            expert.encoder = InverseStep(expert,self.autoencoder,scale,radius,transform,sensitivity)

    def forward(self,x,t,hard=False):
        h = self.autoencoder.encode(x,t)
        p = self.moe.gate(h).softmax(1)
        if hard:
            p = nn.functional.one_hot(p.argmax(1),p.size(1)).to(h)
        pred = 0.
        for k,expert in enumerate(self.moe.experts):
            z = expert.encoder(h,t)
            pred = pred+p[:,k:k+1]*self.autoencoder.decode(expert.decoder(z))
        return pred,p[:,:,None]


@torch.no_grad()
def select(net,x):
    """Find a per-chart constant step that retains the original training cover."""
    work = copy.deepcopy(net).cpu().double().eval()
    pts = x.cpu().double()
    radius = (pts-pts.mean(0)).square().sum(1).mean().sqrt()
    h = encode(work,pts)
    s = work.moe.gate(h)
    mask = s.amax(1,keepdim=True)-s<.5
    logs = []
    for k,e in enumerate(work.moe.experts):
        u,hk = pts[mask[:,k]],h[mask[:,k]]
        z,dz = e.encoder.proposal(hk,hk.new_full((len(hk),1),.99))
        start = None
        for alpha in [2.**-i for i in range(11)]+[0.]:
            y = work.autoencoder.decode(e.decoder(z+alpha*dz))
            r = y-u
            err = r.norm(dim=1)/radius
            rho = worst_secant(u,r)
            if start is None:
                start = dict(full_max=float(err.max()),full_rho=rho)
            if float(err.max())<=.05 and rho<1.:
                break
        else:
            raise ValueError(f'Original chart {k} fails training admission.')
        logs.append(dict(expert=k,n=len(u),alpha=alpha,**start,
                         selected_max=float(err.max()),selected_rho=rho))
    return logs


@torch.no_grad()
def variants(net,x):
    full = Updated(copy.deepcopy(net),x).eval().requires_grad_(False)
    log = select(full,x)
    safe = copy.deepcopy(full)
    for expert,row in zip(safe.moe.experts,log):
        expert.encoder.strength = row['alpha']
    return {'base':net,'step':full,'safe':safe},log
