"""Teach a second gate from disconnected winner regions on unordered training points."""
import argparse
from copy import deepcopy

import numpy as np
import torch
from scipy.spatial import cKDTree

from chord_base import dataset,path
from chord_train import model as parent
from cross_derivative import feature
from island_scan import components,graphs
from join_train import fit
from origin_fit import digest
from pilot import OUT,save_state
from report import rows,table
from sector_split import expand,teach
from sector_split_eval import band,check_gate

ARMS = ('quarter','continue','axis','island')


def teachers(x,scores,k=8):
    """Label the second largest Top1 component; match its mass in the PCA control."""
    obs = x.detach().double().cpu().numpy()
    winner = scores.argmax(1).cpu().numpy()
    active = band(scores).cpu().numpy()
    adj = dict(graphs(x,(k,)))[k]
    targets,records = {},[]
    for j in range(scores.size(1)):
        labels,sizes = components(adj,winner==j)
        ids = np.flatnonzero(active[:,j])
        second = int(sizes[1]) if len(sizes)>1 else 0
        record = dict(expert=j,candidates=len(ids),owners=int(sizes.sum()),
                      components=len(sizes),second=second,selected=int(second>=2*k))
        records.append(record)
        if not record['selected']:
            continue
        # Extend the two main components to the remaining candidates, including ties
        # and tiny fragments. No point is removed from the training domain.
        anchors = np.flatnonzero((labels==0)|(labels==1))
        p = obs[ids]
        near = cKDTree(obs[anchors]).query(p)[1]
        group = labels[anchors[near]]==1
        count = int(group.sum())
        centered = p-p.mean(0)
        axis = centered@np.linalg.eigh(centered.T@centered)[1][:,-1]
        axis *= np.sign(axis[np.abs(axis).argmax()])
        control = np.zeros(len(p),bool)
        control[np.argsort(axis,kind='stable')[-count:]] = True
        if not 0<count<len(ids) or not np.array_equal(group[labels[ids]==1],np.ones(second,bool)):
            raise ValueError('Ambiguous anchors')
        record['positive'] = count
        def target(mask):
            return torch.as_tensor(np.where(mask,2.,-2.),device=x.device,dtype=x.dtype)
        targets[j] = (torch.as_tensor(ids,device=x.device),
                      dict(axis=target(control),island=target(group)))
    return targets,records


def triggered(root,data_seed,seed,mode):
    records = rows(OUT/path(root,data_seed,seed,mode)/'screen.csv')
    return any(int(r['selected']) for r in records)


def model(root,data_seed,seed,mode,arm,device='cpu'):
    if arm not in ARMS:
        raise ValueError(arm)
    net = parent('chordFit',data_seed,seed,mode,'quarter',device)
    if arm=='quarter' or not triggered(root,data_seed,seed,mode):
        return net
    ck = torch.load(OUT/path(root,data_seed,seed,mode)/(arm+'.pth'),map_location=device,weights_only=True)
    if (ck['data_seed'],ck['seed'],ck['mode'],ck['arm'])!=(data_seed,seed,mode,arm):
        raise ValueError('Mismatched checkpoint')
    expand(net,ck['parents'])
    net.load_state_dict(ck['model'])
    return net.eval().requires_grad_(False)


def train(root,data_seed,seed,mode,device):
    key = root,data_seed,seed,mode
    dest = OUT/path(*key)
    dest.mkdir(exist_ok=False,parents=True)
    base = model(*key,'quarter',device)
    x = dataset(data_seed).high.to(device).contiguous()
    h = feature(base,x)
    scores = base.moe.gate(h)
    labels,screen = teachers(x,scores)
    table(dest/'screen.csv',screen)
    print('Selected',list(labels),flush=True)
    records = []
    for arm in ARMS:
        meta = dict(data_seed=data_seed,seed=seed,mode=mode,arm=arm)
        net = base
        parents = list(labels) if arm in ('island','axis') else []
        info = dict(observations=digest(x),steps=0,batch=0,gate=digest(scores))
        if arm!='quarter' and labels:
            net = deepcopy(base)
            if parents:
                teach(net,h,labels,arm,seed)
            info = fit(net,x,seed,'difference')
            save_state(dest/(arm+'.pth'),dict(**meta,parents=parents,model=net.state_dict()))
        other = model(*key,arm,device)
        torch.testing.assert_close(other.state_dict(),net.state_dict(),atol=0,rtol=0)
        lineage = net.moe.gate.parents.cpu() if parents else torch.arange(scores.size(1))
        check_gate(scores.cpu(),net.moe.gate(h).cpu(),lineage)
        records.append(dict(**meta,k=net.moe.n_experts,head_steps=2000 if parents else 0,
                            parameters=sum(p.numel() for p in net.parameters()),
                            triggered=int(bool(labels)),**info))
    table(dest/'training.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root')
    p.add_argument('--data-seed',type=int,required=True)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--mode',choices=('clean','diffusion'),required=True)
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
