"""Joint routing/coordinate training with additional chords from the training tracks."""
import argparse
import copy

import torch

from connected_fit import fit,inputs,scoring,targets
from corridor_audit import audit,track_ids
from learn import experts
from pilot import OUT,save_state
from prior import graph
from report import table
from scale_data import training
from step_eval import arguments
from verify import encode


MODES = ('grow','cap','pool','time','near','across','span','limited')


def upper_loss(scores,labels):
    """Penalize excess confidence in an already correct label."""
    j = labels[:,None]
    other = scores.scatter(1,j,-torch.inf).amax(1)
    lead = scores.gather(1,j)[:,0]-other
    return .05**2*.05*(lead-2.).relu().square().mean()


def temporal(runs):
    ids = []
    offset = 0
    for run in runs:
        if run.size(1)<2:
            raise ValueError('Every track needs at least two observations.')
        a = torch.arange(run.size(0)*run.size(1),device=run.device)+offset
        col = (a-offset)%run.size(1)
        ids.append(torch.stack([torch.where(col>0,a-1,a+1),
                                torch.where(col<run.size(1)-1,a+1,a-1)],1))
        offset += len(a)
    return torch.cat(ids)


@torch.no_grad()
def neighbors(x,track,along,k=8,block=384):
    """Ordinary nearest points, cross-track points, and transverse cross-track points."""
    if (x.ndim!=2 or track.shape!=(len(x),) or along.shape!=(len(x),2)
            or k<2 or k>=len(x) or block<1 or not torch.isfinite(x).all()):
        raise ValueError('Invalid training observations or neighborhood.')
    near,across,span = [],[],[]
    for a in range(0,len(x),block):
        part = slice(a,a+block)
        d = torch.cdist(x[part],x,compute_mode='donot_use_mm_for_euclid_dist')
        d.masked_fill_(d<1.e-8,torch.inf)
        near.append(d.topk(k,largest=False).indices)
        d.masked_fill_(track[part,None]==track[None,:],torch.inf)
        vals,j = d.topk(k,largest=False)
        if not torch.isfinite(vals).all():
            raise ValueError('Not enough distinct neighbors from other tracks.')
        across.append(j)
        # Only use the direction of time variation. Sign and sampling period cancel.
        i0,i1 = along[part].unbind(1)
        tangent = torch.where((i0==i1)[:,None],x[i1]-x[part],x[i1]-x[i0])
        dot = ((x[j]-x[part,None])*tangent[:,None]).sum(2).abs()/vals
        rank = dot.topk(k//2,largest=False).indices
        span.append(j.gather(1,rank))
    return dict(near=torch.cat(near),across=torch.cat(across),span=torch.cat(span))


class Extra:
    """Independent random tape keeps the original minibatches and diffusion noise fixed."""
    def __init__(self,mode,points,h,index,scale,cfg):
        self.mode,self.x,self.h,self.scale = mode,points,h,scale
        self.links = index.get('span' if mode=='limited' else mode)
        self.row = torch.arange(cfg.batch,device=points.device)
        self.step = self.row.new_zeros(1)
        rng = torch.Generator().manual_seed(101+cfg.seed)
        self.tape = torch.randint(len(points)*8,(cfg.steps+8,cfg.batch),generator=rng).to(points.device)

    def __call__(self,net,scores,labels):
        loss = upper_loss(scores,labels) if self.mode in ('cap','limited') else scores.new_zeros(())
        if self.mode=='cap':
            return loss
        draw = self.tape.index_select(0,self.step)[0]
        self.step.add_(1)
        i = draw//8
        h = self.h[i]
        # Route by the current gate. Clean archive assignments have no gradient.
        k = net.moe.gate(h).detach().argmax(1)
        if self.mode=='pool':
            r = net.autoencoder.decode(experts(net.moe,h)[0][self.row,k])-self.x[i]
            return loss+r.square().mean()*self.scale**2
        j = self.links[i,draw%self.links.size(1)]
        pts = torch.cat([self.x[i],self.x[j]])
        f = experts(net.moe,torch.cat([h,self.h[j]]))[0]
        a,b = f.chunk(2)
        pred = net.autoencoder.decode(torch.cat([a[self.row,k],b[self.row,k]]))
        e,u = (pred-pts).chunk(2)
        length2 = (self.x[i]-self.x[j]).square().mean(1).clamp_min(1.e-10/self.scale**2)
        ratio = (e-u).square().mean(1)/length2
        return loss+.5*(e.square().mean()+u.square().mean())*self.scale**2+.05**2*ratio.mean()


def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,state,x,scale,ts,_ = inputs(cfg)
    data = x.cpu().numpy()
    adj,_ = graph(data,8)
    runs = [v.to(x) for v in training(cfg,x,tracks_only=True)]
    with torch.no_grad():
        original = scoring({'base':net},x)['base_bounded']
        scores = original.moe.gate(encode(net,x)).cpu().numpy()
        labels = targets(data,adj,scores,'grow',cfg.seed)
        pts = torch.cat([v.flatten(0,1) for v in runs])
        h = torch.cat([encode(net,u) for u in pts.split(1024)])
        links = dict(time=temporal(runs))
        links.update(neighbors(pts,track_ids(runs),links['time']))
    train,details = [],[]
    for mode in cfg.modes:
        print(mode,flush=True)
        model = copy.deepcopy(net)
        extra = None if mode=='grow' else Extra(mode,pts,h,links,scale,cfg)
        fit(model,x,ts,scale,adj,labels,cfg,extra)
        if not all(torch.equal(p,q) for p,q in zip(net.autoencoder.parameters(),model.autoencoder.parameters())):
            raise ArithmeticError('Changed backbone.')
        if mode=='grow':
            group = cfg.start.split('/')[1]
            ref = torch.load(OUT/f'fitF/{group}/grow/{cfg.name}.pth',map_location='cpu',weights_only=True)
            delta = max(float((p.cpu()-ref['model'][key]).abs().max()) for key,p in model.state_dict().items())
            print('historical grow parameter deviation',delta,flush=True)
        folder = dest/mode
        folder.mkdir()
        save_state(folder/f'{cfg.name}.pth',dict(state,model=model.state_dict(),
                   corridor=dict(start=cfg.start,seed=cfg.seed,steps=cfg.steps,batch=cfg.batch,mode=mode)))
        with torch.no_grad():
            row,charts = audit(model.double().eval(),x.double(),[v.double() for v in runs],scale)
        train.append(dict(tag=mode,**row))
        details.extend(dict(tag=mode,**r) for r in charts)
        print(mode,row,flush=True)
    table(dest/'train.csv',train)
    table(dest/'charts.csv',details)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--steps',type=int,default=3000)
    p.add_argument('--batch',type=int,default=120)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p))
