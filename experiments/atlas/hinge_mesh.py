"""Transfer only the membership guard to unordered observations of analytic shapes."""
import argparse
import copy
import math

import torch

from braid_fit import anchors,branch,fit
from direction_mesh import run
from hinge_fit import cost,deficit,source
from pact_decode import training_ties
from pact_surface import chords
from pilot import OUT,SHAPES,prepare
from ramp_band import pairs
from verify import encode


MODES = ('refine','alone','frames','reserve')


class Guard:
    @torch.no_grad()
    def __init__(self,net,x,p,pair,cfg):
        keys = torch.stack((pair,pair.flip(1)),1).flatten(0,1)
        self.tie = source(net,encode(net,p.float()).repeat_interleave(2,0),keys,cfg)
        h = encode(net,x)
        idx,keys = pairs(net.moe.gate(h))
        self.frame = source(net,h[idx],keys,cfg)
        self.step = idx.new_zeros(1)
        self.strength = cfg.strength

    def setup(self,mode):
        self.mode = mode
        self.step.zero_()

    def __call__(self,net):
        if self.mode not in MODES:
            from hinge_room import protect
            term = protect(net,self.frame,self.tie,self.step,self.mode)
            self.step.add_(1)
            return term/self.strength**2
        h,keys,_,old,tape = self.frame if self.mode=='frames' else self.tie
        i = tape.index_select(0,self.step)[0]
        self.step.add_(1)
        y = branch(net,h[i],keys[i,0])
        return cost(deficit(net,y,keys[i]),old[i],self.mode)*(.02/self.strength)**2


def build(net,x,name,cfg):
    root = OUT/cfg.reference/str(cfg.seed)/name
    state = torch.load(root/'band.pth',map_location='cpu',weights_only=True)
    if len(state)!=net.moe.n_experts:
        raise ValueError('Unexpected chart count.')
    for expert,weights in zip(net.moe.experts,state):
        expert.decoder.load_state_dict(weights)
    data = chords(x.double())
    p,_,pair,stats = training_ties(copy.deepcopy(net).double(),data)
    ts = prepare(name,1)[3] if cfg.seed==1 else net.switch_time
    unit = math.sqrt(len(x))/float((x-x.mean(0)).norm())
    extra = Guard(net,x,p,pair,cfg)
    pool = anchors(net,x)
    models = {'band':net}
    rows = []
    for tag in cfg.modes:
        model = copy.deepcopy(net)
        with torch.enable_grad():
            fit(model,x,ts,unit,pool,extra,tag,cfg)
        rows.append(dict(tag=tag,edges=len(data[0]),**stats))
        models[tag] = model
        path = OUT/cfg.tag/str(cfg.seed)/name/(tag+'.pth')
        torch.save([e.encoder.state_dict() for e in model.moe.experts],path)
    return models,rows


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--reference',required=True)
    p.add_argument('--device',default='cuda')
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--batch',type=int,default=128)
    p.add_argument('--steps',type=int,default=2000)
    p.add_argument('--size',type=int,default=64)
    p.add_argument('--names',nargs='+',default=SHAPES,choices=SHAPES)
    p.add_argument('--room',action='store_true')
    cfg = p.parse_args()
    cfg.modes = MODES
    if cfg.room:
        from hinge_room import MODES as room_modes
        cfg.modes = room_modes
    cfg.observed = False
    cfg.strength = .015
    torch.set_num_threads(1)
    for name in cfg.names:
        run(name,cfg,lambda net,x:build(net,x,name,cfg))
