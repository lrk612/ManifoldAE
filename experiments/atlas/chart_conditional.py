"""Match local conditional means through decoder slopes, using training points only."""
import torch

import chart_tracks
from pilot import neighbors
from verify import encode
from step_eval import arguments


TAGS = ('obs_cov','code_cov','noise_cov')


def moments(x,z,ids):
    """Equal-weight empirical covariance about the neighborhood mean."""
    def centered(u):
        a = u[ids]
        return a-a.mean(1,keepdim=True)
    dx,dz = centered(x),centered(z)
    n = ids.size(1)
    return dz.mT@dz/n,dz.mT@dx/n,dx.square().sum((1,2))/n


def conditional(dA,dy,cov,weight,radius,noise=0.,target_energy=0.):
    """Normal equations for E||delta_x - delta_z (dy + dA W)||^2 per unit variance."""
    C,Q,energy = cov
    if (energy<=0).any():
        raise ValueError('Degenerate observation neighborhood.')
    S = C+noise
    # The loss itself needs no inverse. Use the pseudoinverse for the diagnostic only.
    best = torch.linalg.pinv(S,hermitian=True,rtol=1.e-10)@Q
    explained = (best*Q).sum((1,2))/(energy+target_energy)
    if not torch.isfinite(explained).all() or explained.min() < -1.e-6 or explained.max()>1.+1.e-6:
        raise ArithmeticError('Invalid explained fraction.')
    w = (weight*(.025*radius)**2/energy)[:,None,None]
    lhs = dA.flatten(0,1).T
    G = lhs@(w*(S@dA)).flatten(0,1)
    H = lhs@(w*(Q-S@dy)).flatten(0,1)
    return G,H,dict(explained=float(explained.mean()),p05=float(explained.quantile(.05)))


def derivatives(base,expert,local,x,z):
    """Differentiate the decoder features, current inverse and clean observation code."""
    def predict(u):
        return local.design(u),base.autoencoder.decode(expert.decoder(u))
    columns = [torch.func.jvp(predict,(z,),(v.expand_as(z),))[1]
               for v in torch.eye(z.shape[1],device=z.device,dtype=z.dtype)]
    dA,dy = (torch.stack(part,1) for part in zip(*columns))
    # Each row depends only on its own input. Differentiate the clean end at .99*x.
    def codes(u):
        return expert.encoder(encode(base,u)).sum(0)
    J = torch.func.jacrev(codes)(x).transpose(0,1)
    return dA,dy,J


def penalty(base,expert,local,x,z,w,radius):
    """Two neighborhood choices and a first-order noisy-code sensitivity control."""
    dA,dy,J = derivatives(base,expert,local,x,z)
    noise = (.01/.99)**2*(J@J.mT)
    def nearby(u):
        ids = neighbors(u,min(32,len(u)-1))
        return moments(x,z,ids)
    observed = nearby(x)
    code = nearby((z-local.origin)@local.precondition)
    return dict(obs_cov=conditional(dA,dy,observed,w,radius),
                code_cov=conditional(dA,dy,code,w,radius),
                noise_cov=conditional(dA,dy,code,w,radius,noise))


if __name__=='__main__':
    chart_tracks.run(arguments(),penalty=penalty,tags=TAGS)
