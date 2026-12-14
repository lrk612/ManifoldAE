"""Independent continuous-root checks and paired coverage on held-out trajectories."""
import argparse

import torch

from arc_search import positions
from corridor_eval import restore
from pact_members import compare,masks,membership
from rank_swap import run
from spatial_fit import margins
from step_eval import arguments
from verify import encode


def frozen(cfg,base,x):
    if cfg.modes[0]!='start' or len(set(cfg.modes))!=len(cfg.modes):
        raise ValueError('Start with the unmodified gate and use distinct names.')
    nets = {tag:restore(cfg,base,tag).double() for tag in cfg.modes}
    ref = nets['start'].state_dict()
    for net in nets.values():
        for key,value in net.state_dict().items():
            if not key.startswith('moe.gate.') and not torch.equal(value,ref[key]):
                raise ValueError('Coordinates or decoder changed.')
    return nets,{k:{} for k in nets}


def roots(net,buf,cache,witness,row):
    """Use the same confirmed points as the main evaluation, including both ends."""
    x = buf[0]
    if 'continuous' not in row:
        for k,(a,t) in enumerate(cache):
            if len(a):
                p = positions(buf[2],a.to(x.device),t.to(x))
                # Membership on the original Hermite arc, as in corridor_audit.
                live = (margins(net,encode(net,p))[:,k]>0).view(-1,2).all(1)
                witness.append((k,p.view(-1,2,x.size(1))[live].flatten(0,1)))
    if not witness:
        return x[:0],x.new_empty((0,),dtype=torch.long)
    values = torch.cat([v for _,v in witness])
    ids = torch.cat([x.new_full((len(v)//2,),k,dtype=torch.long) for k,v in witness])
    if len(ids)!=row.get('continuous',row['active']):
        raise ArithmeticError('Root count mismatch.')
    return values,ids


def removed(net,points,unit):
    """How many fixed roots leave their chart, and are their ends still usable?"""
    x,k = points
    if not len(k):
        return 0,0,0
    m,g = masks(*membership(net,x,unit))
    out = ~m.gather(1,k.repeat_interleave(2)[:,None]).view(-1,2).all(1)
    covered = g.any(1).view(-1,2).all(1)
    apart = ~m.view(len(k),2,-1).all(1).any(1)
    return int(out.sum()),int((out&covered).sum()),int((out&covered&apart).sum())


class Paired:
    def __call__(self,net,tag,buf,cache,witness,unit,row):
        current = roots(net,buf,cache,witness,row)
        frames = membership(net,buf[0],unit)
        if tag=='start':
            self.base,self.roots,self.frames = net,current,frames
        before,after = len(self.roots[1]),len(current[1])
        lost,usable,apart = removed(net,self.roots,unit)
        gained,_,_ = removed(self.base,current,unit)
        return dict(before=before,after=after,lost=lost,usable=usable,apart=apart,gained=gained,
                    residual=after-before+lost-gained,**compare(self.frames,frames))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--models',required=True)
    p.add_argument('--modes',nargs='+',required=True)
    run(arguments(parser=p),frozen,Paired())
