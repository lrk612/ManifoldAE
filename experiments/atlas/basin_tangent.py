"""Teach each neural inverse to preserve the whole local tangent, including chart interiors."""
import torch

from basin_fit import arguments,key,model
from basin_scan import source
from cross_derivative import feature,local
from join_train import fit
from origin_fit import digest
from pilot import OUT,neighbors,save_state
from report import rows,table


def stencil(x,d,scale,seed):
    # Choose tangent planes using only the observation cloud. A separate CPU
    # generator preserves all of the main trainer's random minibatches.
    nn = neighbors(x,16)
    delta = x[nn]-x[:,None]
    basis = torch.linalg.svd(delta.double().cpu(),full_matrices=False).Vh[:,:d].to(x)
    choice = torch.randint(8,(len(x),),generator=torch.Generator().manual_seed(seed))
    midpoint = x+.5*delta[torch.arange(len(x)),choice]
    center = torch.stack((x,midpoint),1)
    eps = .001*scale.sqrt()
    signs = x.new_tensor([1.,-1.])
    points = center[:,:,None,None]+eps*basis[:,None,:,None]*signs[:,None]
    return points,basis,eps


class Tangent:
    def __init__(self,net,x,h,idx,k,scale,seed):
        self.enc = [e.encoder for e in net.moe.experts]
        self.dec = [e.decoder for e in net.moe.experts]
        d = self.enc[0][-1].out_features
        self.idx,self.k = idx,k
        with torch.no_grad():
            p,self.basis,self.eps = stencil(x,d,scale,seed)
            h = torch.cat([feature(net,t) for t in p.reshape(-1,x.size(1)).split(1024)])
            self.h = h.view(len(x),2,2*d,-1)

    def loss(self,net,h,a):
        # Alternate sample and midpoint probes. The same expert handles + and -.
        idx,k = self.idx[a],self.k[a]
        center = torch.arange(len(a),device=a.device)%2
        z = local(self.enc,k,self.h[idx,center])
        y = net.autoencoder.decode(local(self.dec,k,z))
        derivative = (y[:,::2]-y[:,1::2])/(2*self.eps)
        return .01*self.reduce((derivative-self.basis[idx]).square().sum(2))

    @staticmethod
    def reduce(squared):
        return squared.mean()


class Tail(Tangent):
    @staticmethod
    def reduce(squared):
        # Route the same total loss weight to the worst 1/16 of the batch.
        error = squared.mean(1)
        return error.topk(max(1,len(error)//16)).values.mean()


def trained(folder,name,device='cpu'):
    ck = torch.load(folder/'final.pth',map_location=device,weights_only=True)
    if key(name,ck['data_seed'],ck['seed'],ck['mode'],ck['trial'])!=folder.name:
        raise ValueError('Changed tangent checkpoint')
    net = model(OUT/'basinFit'/folder.name,name,device,initial=True)
    net.load_state_dict(ck['model'])
    return net.eval().requires_grad_(False)


def train(tag,name,data_seed,seed,mode,trial,device,tail=False):
    stem = key(name,data_seed,seed,mode,trial)
    base = OUT/'basinFit'/stem
    dest = OUT/tag/stem
    row, = rows(base/'training.csv')
    net = model(base,name,device,initial=True)
    # Restore just the gate. Experts and shared decoder start before Difference.
    reference = model(base,name,device)
    net.moe.gate.load_state_dict(reference.moe.gate.state_dict())
    x = source(name,data_seed).high.contiguous().to(device)
    if digest(x)!=row['observations']:
        raise ValueError('Wrong tangent data')
    dest.mkdir(exist_ok=False,parents=True)
    info = fit(net,x,seed,'difference',extra=Tail if tail else Tangent)
    if any(str(info[k])!=row[k] for k in ('observations','gate','graph','steps','batch','edges','candidates')):
        raise ValueError('Changed training gate, samples or budget')
    meta = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,k=net.moe.n_experts,
                source=row['arms'],arms='tail' if tail else 'tangent',reset=0)
    save_state(dest/'final.pth',dict(**meta,model=net.state_dict()))
    torch.testing.assert_close(trained(dest,name,device).state_dict(),net.state_dict(),rtol=0,atol=0)
    table(dest/'training.csv',[dict(**meta,**info)])


if __name__=='__main__':
    p = arguments()
    p.add_argument('--tail',action='store_true')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
