"""Preserve the relative gate scores of both charts when either one decodes."""
import torch

from learn import experts
from verify import encode


def deficits(scores,pair):
    """Include all competitors in the maximum. A third chart can win after decoding."""
    return scores.amax(1,keepdim=True)-scores.gather(1,pair)


def pairs(scores):
    # Use ordered pairs. Each ordered observation needs one decode from its first chart.
    live = scores.amax(1,keepdim=True)-scores<.5
    ids = torch.where(live.sum(1)>1)[0]
    mask = live[ids]
    diff = ~torch.eye(scores.size(1),device=scores.device,dtype=torch.bool)
    i,k,j = torch.where(mask[:,:,None]&mask[:,None,:]&diff)
    return ids[i],torch.stack((k,j),1)


class GateMatch:
    @torch.no_grad()
    def __init__(self,net,obs,p,pair,mode,cfg):
        self.net = net
        if mode=='tie':
            h = encode(net,p).repeat_interleave(2,0)
            self.keys = torch.stack([pair,pair.flip(1)],1).flatten(0,1)
        elif mode=='band':
            features = encode(net,obs)
            index,self.keys = pairs(net.moe.gate(features))
            h = features[index]
        else:
            raise ValueError('Unknown overlap source.')
        if not len(h):
            raise ValueError('Empty overlap training set.')
        self.h = h
        self.goal = deficits(net.moe.gate(h),self.keys)
        # An independent stream preserves all reconstruction and cycle mini-batches.
        g = torch.Generator().manual_seed(cfg.seed+9141)
        self.draw = torch.randint(len(h),(cfg.steps+8,cfg.batch),generator=g).to(h.device)
        self.step = self.keys.new_zeros(1)
        self.row = torch.arange(cfg.batch,device=h.device)
        print('ordered training pairs',mode,len(h),flush=True)

    def __call__(self):
        idx = self.draw.index_select(0,self.step)[0]
        self.step.add_(1)
        keys = self.keys[idx]
        f = experts(self.net.moe,self.h[idx])[0]
        y = self.net.autoencoder.decode(f[self.row,keys[:,0]])
        current = deficits(self.net.moe.gate(encode(self.net,y)),keys)
        return 2*((1+(current-self.goal[idx]).square()).sqrt()-1).mean()
