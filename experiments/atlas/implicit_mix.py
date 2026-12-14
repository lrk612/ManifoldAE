"""Do small Soft tails outside the measured chart domains destabilize the derivative?"""
import torch
from torch import nn

from pilot import OUT
from core.model import MoE_AE
from implicit_check import trained
from implicit_grid import audit as dense
from implicit_guard import guarded
from inverse_audit import arguments,audit
from overlap_inverse import Clean,outputs
from overlap_residual import points
from partition import weights
from report import table
from verify import encode


def supported(s):
    # Keep the raw maximizer even on a plateau of the C1 cutoff. The closed
    # support lies inside the same open 0.5-margin domain used for evaluation.
    a = weights(s,.49)*s.softmax(-1)
    return a/a.sum(-1,keepdim=True)


class Supported(MoE_AE):
    probabilities = staticmethod(supported)

    def __init__(self,base):
        nn.Module.__init__(self)
        self.gate,self.experts,self.n_experts = base.gate,base.experts,base.n_experts

    def expert_outputs(self,h):
        return outputs(self,h),self.probabilities(self.gate(h))


@torch.no_grad()
def run(cfg):
    def construct(early,state,saved,p,device):
        mode = cfg.mode
        rule = supported if mode=='fit' else None
        source,record = trained(state,saved,p,device,.1,.02,rule)
        net = guarded(early,state,saved,p,device,source=source)
        if mode!='raw':
            net.moe = Supported(net.moe).eval()
        # Audit the original chart domains, including their narrow outer bands.
        test = guarded(nn.Identity(),state,saved,p,device,source=source).double()
        test.autoencoder.enc = Clean()
        q = points(p,cfg.name,384)[0].to(device)
        row = dense(test,q)
        small = q[::101]
        logits = test.moe.gate(encode(test,small))
        w = supported(logits)
        if not (w.argmax(1)==logits.argmax(1)).all():
            raise ValueError('Top-1 changed.')
        if w[logits.amax(1,keepdim=True)-logits>=.5].count_nonzero():
            raise ValueError('Active beyond chart support.')
        print('grid',mode,row,flush=True)
        table(OUT/cfg.dest/'dense.csv',[dict(name=cfg.name,seed=state['seed'],mode=mode,
                                              degree=record['degree'],**row)])
        return net

    audit(cfg,construct)


if __name__=='__main__':
    parser = arguments()
    parser.add_argument('--mode',choices=['raw','frozen','fit'],default='fit')
    run(parser.parse_args())
