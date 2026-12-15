"""Fix the split gate and compare whole-edge and local directional agreement."""
import argparse
from copy import deepcopy

import torch

from chord_base import dataset,initial,path
from cross_derivative import feature,local
from join_train import fit,network
from pilot import OUT,neighbors,prepare,save_state,SHAPES
from report import table
from sector_split import targets,teach,expand,load_model

PENALTIES = ('double','local','plane')
AIM = ('aim','coupled')
ARMS = ('difference','continue','spatial','residual',*PENALTIES)
RISK = ('tail','guard')
MARGIN = ('axis','quarter')


def tail_loss(error,batch):
    # Keep the original relative weight between candidates and boundary endpoints.
    excess = (error.clamp_min(1.e-12).sqrt()-.025).relu().square()
    return 4*(excess[:batch].mean()+.5*excess[batch:].mean())


def directions(x,edges,k,arm):
    if arm=='local':
        sec = x[edges[:,1]]-x[edges[:,0]]
        v = torch.nn.functional.normalize(sec,dim=1)
        return v[:,None,None].expand(-1,2,1,-1)
    if arm!='plane':
        raise ValueError(arm)
    # Tangent estimates at each endpoint use only unordered training observations.
    ids,index = edges.flatten().unique(return_inverse=True)
    near = neighbors(x,16)[ids]
    delta = x[near]-x[ids,None]
    # A small CPU SVD avoids forming a dense D x D covariance per sample.
    axes = torch.linalg.svd(delta.double().cpu(),full_matrices=False).Vh[:,:k].to(x)
    return axes[index].reshape(len(edges),2,k,x.size(1))


def disagreement(y,eps):
    # [expert, edge, endpoint, direction, sign, observation]
    gap = y[0]-y[1]
    d = (gap[...,1,:]-gap[...,0,:])/(2*eps)
    return d.square().sum(-1).mean(-1).amax(-1).mean()


def mean_error(y,eps,v):
    # Derivative of the average reconstruction along the observed direction.
    avg = .5*(y[0]+y[1])
    du = (avg[...,1,:]-avg[...,0,:])/(2*eps)
    return (du-v).square().sum(-1).mean(-1).amax(-1).mean()


def regularizer(arm):
    if arm not in PENALTIES+AIM:
        raise ValueError(arm)
    def prepare_loss(net,x,edges,scale):
        # Difference already carries .01 * ||(D_i-D_j)v/2||^2 on full chords.
        if arm=='double':
            return lambda choice,u,s:.01*s
        enc = [m.encoder for m in net.moe.experts]
        dec = [m.decoder for m in net.moe.experts]
        eps = .001*scale.sqrt()
        v = directions(x,edges,enc[0][-1].out_features,'local' if arm in AIM else arm)
        d = v.size(2)
        sign = x.new_tensor([-1.,1.])
        probe = x[edges][:,:,None,None]+eps*v[:,:,:,None]*sign[:,None]
        with torch.no_grad():
            h = torch.cat([feature(net,p) for p in probe.reshape(-1,x.size(1)).split(4096)])
            stencil = h.view(len(edges),4*d,-1)
        def loss(choice,u,s):
            # assignments reverses the second row of experts. Both see identical stencils.
            z = local(enc,u,stencil[choice].repeat(2,1,1))
            y = net.autoencoder.decode(local(dec,u,z))
            y = y.reshape(2,len(choice),2,d,2,-1)
            if arm in AIM:
                common = mean_error(y,eps,v[choice])
                if arm=='aim':
                    return .0025*common
                return .0025*(common+disagreement(y,eps))
            return .0025*disagreement(y,eps)
        return loss
    return prepare_loss


def model(root,data_seed,seed,mode,arm,device='cpu'):
    if arm not in ARMS+AIM+RISK+MARGIN or mode not in ('clean','diffusion'):
        raise ValueError((mode,arm))
    if data_seed==1 and arm not in PENALTIES+AIM+RISK+MARGIN:
        return load_model('sectorPlain' if mode=='clean' else 'sectorSplit',
                          seed,arm,device,mode=='clean')
    base = initial(root,data_seed,seed,mode,device)
    folder = OUT/path(root,data_seed,seed,mode)
    dest = folder/('base.pth' if arm=='difference' else arm+'.pth')
    ck = torch.load(dest,map_location=device,weights_only=True)
    if (ck['data_seed'],ck['seed'],ck['mode'],ck.get('arm','difference'))!=(data_seed,seed,mode,arm):
        raise ValueError('Wrong data or arm')
    if arm in MARGIN and ck.get('reuse')=='residual':
        return model(root,data_seed,seed,mode,'residual',device)
    expand(base,ck.get('parents',[]))
    base.load_state_dict(ck['model'])
    return base.eval().requires_grad_(False)


def train(root,data_seed,seed,mode,device,arms):
    folder = OUT/path(root,data_seed,seed,mode)
    folder.mkdir(exist_ok=True,parents=True)
    base = model(root,data_seed,seed,mode,'difference',device)
    x = dataset(data_seed).high.to(device).contiguous()
    h,labels,select = targets(base,x)
    trained = {}
    for arm in arms:
        if arm=='difference' or arm not in ARMS+AIM+RISK or (data_seed==1 and arm not in PENALTIES+AIM+RISK):
            raise ValueError(arm)
        ck = folder/(arm+'.pth')
        log = folder/(arm+'.csv')
        if ck.exists() or log.exists():
            raise FileExistsError(ck)
        kind = 'residual' if arm in PENALTIES+AIM+RISK else arm
        parents = [] if kind=='continue' else list(labels)
        if kind not in trained:
            net = deepcopy(base)
            if parents:
                teach(net,h,labels,kind,seed)
            trained[kind] = net
        net = deepcopy(trained[kind])
        direction = 'plane' if arm=='guard' else arm
        penalty = regularizer(direction) if direction in PENALTIES+AIM else None
        stats = fit(net,x,seed,'difference',edge_loss=penalty,
                    tail_loss=tail_loss if arm in RISK else None)
        meta = dict(data_seed=data_seed,seed=seed,mode=mode,arm=arm)
        save_state(ck,dict(**meta,parents=parents,model=net.state_dict()))
        check = model(root,data_seed,seed,mode,arm,device)
        torch.testing.assert_close(net.state_dict(),check.state_dict(),rtol=0,atol=0)
        info = dict(**meta,k=net.moe.n_experts,parameters=sum(p.numel() for p in net.parameters()),
                    splits=len(parents),conflicts=sum(r['conflicts'] for r in select),**stats)
        table(log,[info])


def surface(tag,name,seed,device,arms):
    # No conflicts on these controls. Repeat the same optimizer budget as Difference.
    from join_train import location
    base = network('joinDiff',name,seed,'start',device)
    x = prepare(name,base.data_seed)[1].to(device).contiguous()
    for arm in arms:
        dest = location(tag,name,seed,arm)
        if dest.exists():
            raise FileExistsError(dest)
        net = deepcopy(base)
        info = fit(net,x,seed,'difference',edge_loss=regularizer(arm))
        row = dict(name=name,seed=seed,data_seed=base.data_seed,arm=arm,**info)
        dest.parent.mkdir(exist_ok=True,parents=True)
        save_state(dest,dict(model=net.state_dict(),**row))
        table(OUT/tag/f'{name}_{seed}_{arm}_fit.csv',[row])


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),default='diffusion')
    p.add_argument('--device',default='cuda')
    p.add_argument('--arms',nargs='+',choices=ARMS[1:]+RISK+AIM,default=PENALTIES)
    p.add_argument('--surface',choices=SHAPES)
    torch.set_num_threads(1)
    args = p.parse_args()
    if args.surface:
        surface(args.root,args.surface,args.seed,args.device,args.arms)
    else:
        del args.surface
        train(**vars(args))
