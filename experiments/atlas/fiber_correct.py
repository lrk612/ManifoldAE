"""Train on collisions missed by the longitudinal alignment filter."""
import argparse

import torch

from arc_search import positions
from braid_fit import branch,run
from coverage_probe import checkpoint
from hinge_room import Interior
from pilot import OUT
from report import table
from step_eval import arguments
from verify import encode


MODES = ('point','relative','absolute','half')


def penalty(y,x,energy,mode):
    """All displacements use the training RMS radius as the unit of length."""
    residual = y-x
    dx = (x[:,1]-x[:,0]).norm(dim=1)
    error = (residual[:,1]-residual[:,0]).norm(dim=1)
    if mode=='point':
        return residual.square().sum(2).mean()/energy
    if mode=='absolute':
        return error.square().mean()/energy
    if mode=='relative':
        return (error/dx.clamp_min(.002)).square().mean()
    if mode=='half':
        # On a collision this is the same value as absolute. Permit small errors.
        return (2.*error-dx).relu().square().mean()/energy
    raise ValueError('Unknown collision objective.')


class Collision(Interior):
    @torch.no_grad()
    def __init__(self,net,data,bank,unit,cfg):
        super().__init__(net,data,bank,unit,cfg)
        raw = checkpoint(OUT/cfg.roots/'roots.pth')
        if (raw['name'],raw['start'],raw['models'])!=(cfg.name,cfg.start,cfg.models):
            raise ValueError('Different training root bank.')
        device = data[0].device
        r = {k:v.to(device) for k,v in raw['roots'].items()}
        q = positions(data,r['pair'],r['t']).view(len(r['k']),2,-1)
        gap = (q[:,0]-q[:,1]).norm(dim=1)*unit
        torch.testing.assert_close(gap,r['gap'])
        if not len(gap) or not (gap>0.).all():
            raise ValueError('Need distinct input pairs.')
        self.k = r['k']
        self.obs = q.float()*unit
        self.h = torch.cat([encode(net,w) for w in q.float().flatten(0,1).split(512)]).view(len(q),2,-1)
        self.energy = gap.square().mean().float()
        self.indices = torch.randint(len(q),(cfg.steps+8,cfg.batch//2),
                                    generator=torch.Generator().manual_seed(cfg.seed+8921)).to(device)
        same = branch(net,self.h.flatten(0,1),self.k.repeat_interleave(2)).view_as(self.obs)*unit
        report = {m:float(penalty(same,self.obs,self.energy,m)) for m in MODES}
        table(OUT/cfg.tag/'initial.csv',[dict(n=len(q),energy=float(self.energy),**report)])

    def setup(self,mode):
        super().setup('double')
        self.kind = mode

    def __call__(self,net):
        i = self.indices.index_select(0,self.step)[0]
        h = self.h[i].flatten(0,1)
        y = branch(net,h,self.k[i].repeat_interleave(2)).view(len(i),2,-1)
        value = penalty(y*self.unit,self.obs[i],self.energy,self.kind)
        return super().__call__(net)+value


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--bank',required=True)
    p.add_argument('--roots',required=True)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--seed',type=int,default=1)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--strength',type=float,default=.015)
    p.add_argument('--modes',nargs='+',choices=MODES,default=MODES)
    run(arguments(parser=p),Collision)
