"""Evaluate a shared inverse on the original switch set and the original noise draws."""
import torch

from pilot import OUT,SHAPES
from compact_test import paired
from coverage_probe import checkpoint
from domain_readout import arguments
from pair_eval import groups,samples
from report import rows,table
from tangent_direct import data,restore
from tangent_eval import scores,DeviceEncoder
from topology import _mesh
from step_probe import probe
import transition


def mesh(net,p,name,device):
    raw,basis = _mesh(name,16384 if name=='circle' else 128)[:2]
    a = torch.as_tensor(p.info['ds'].projection_matrix,device=device,dtype=torch.double)
    x = torch.as_tensor(raw,device=device)@a.T
    b = torch.linalg.qr(a@torch.as_tensor(basis,device=device),mode='reduced').Q
    row = probe(net,x,b)
    row['overlap_sites'] = row.pop('overlap')
    net.cpu()
    net.autoencoder.enc = DeviceEncoder(net.autoencoder.enc,device)
    seam = transition.evaluate(net,name,n=96)
    for key in ('edges','both_ok','overlap','gap_max','transition_c1_max','cycle_jac_max'):
        row[key] = seam[key]
    return row


@torch.no_grad()
def run(cfg):
    state = checkpoint(OUT/cfg.tag/'model.pth')
    cfg.name = state['name']
    early,p = data(cfg)
    seq,factor = groups(cfg,p)
    test = seq['test'].to(p.a)
    small = test[torch.linspace(0,len(test)-1,min(512,len(test)),device=test.device).long()]
    for mode in cfg.modes:
        dest = OUT/cfg.dest/mode
        row, = rows(dest/'fit.csv')
        if row['tag']!=cfg.tag or row['mode']!=mode:
            raise ValueError('Wrong readout.')
        out = dest/'check'
        out.mkdir(exist_ok=False)
        net = restore(early.float(),state).to(cfg.device)
        base = restore(early,state).to(cfg.device)
        readout = checkpoint(dest/'readout.pth')
        # Use a new buffer. load_state_dict may reuse CPU tensors in state.
        net.autoencoder.dec.readout = readout.to(cfg.device).clone()
        scores(net,seq,factor,cfg.name,out)
        v0,v = paired(base,net,small,factor)
        sample = samples(net,cfg,p,test,factor)
        table(out/'sample.csv',[dict(v_base=v0,v=v,**sample)])
        print(mode,'v',v,'W1',sample['soft_w1'],flush=True)
        del base
        if cfg.name in SHAPES:
            result = mesh(net.double(),p,cfg.name,cfg.device)
            table(out/'mesh.csv',[result])
            print(mode,'domain',result['domain_bad'],'soft',result['soft_bad'],
                  'both',result['both_ok'],'gap',result['gap_max'],flush=True)
        del net


if __name__=='__main__':
    torch.set_num_threads(1)
    run(arguments())
