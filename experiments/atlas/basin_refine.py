"""Apply Quarter then Island once to the stress-selected Lorenz atlas."""
import torch

from basin_fit import arguments,key,model
from basin_scan import source as dataset
from cross_derivative import feature
from island_fit import teachers
from join_train import fit
from origin_fit import digest
from pilot import OUT,save_state
from report import rows,table
from sector_split import expand,targets,teach
from sector_split_eval import check_gate

STAGES = ('quarter','island')


def refined(folder,name,device='cpu'):
    ck = torch.load(folder/'final.pth',map_location=device,weights_only=True)
    group = key(name,ck['data_seed'],ck['seed'],ck['mode'],ck['trial'])
    if (name!='lorenz' or ck['name']!=name or folder.name!=group
            or 'stress' not in ck['arms'].split('_') or tuple(ck['splits'])!=STAGES):
        raise ValueError('Mismatched stress refinement')
    net = model(OUT/ck['source']/group,name,device,initial=True)
    lineage = list(range(net.moe.n_experts))
    gates = []
    for stage in STAGES:
        selected = ck['splits'][stage]
        if selected:
            direct = list(range(len(lineage)))+selected
            expand(net,selected)
            gates.append((net.moe.gate,direct))
            lineage = [lineage[j] for j in direct]
    net.load_state_dict(ck['model'])
    if lineage!=ck['parents'] or any(g.parents.tolist()!=ids for g,ids in gates):
        raise ValueError('Incorrect parent mapping')
    return net.eval().requires_grad_(False)


def step(net,x,stage,seed):
    if stage=='quarter':
        h,labels,screen = targets(net,x,fallback=.25)
        scores = net.moe.gate(h)
        for row in screen:
            row.setdefault('extra',0)
            row['selected'] = int(row['expert'] in labels)
    elif stage=='island':
        # Recompute the components after Quarter, including all newly added experts.
        h = feature(net,x)
        scores = net.moe.gate(h)
        labels,screen = teachers(x,scores)
    else:
        raise ValueError(stage)
    k = scores.size(1)
    selected = list(labels)
    if ([r['expert'] for r in screen]!=list(range(k)) or
            [r['expert'] for r in screen if r['selected']]!=selected):
        raise ValueError('Inconsistent selection')
    info = dict(observations=digest(x),gate=digest(scores),steps=0,batch=0)
    if selected:
        teach(net,h,labels,'residual' if stage=='quarter' else 'island',seed)
        info = fit(net,x,seed,'difference')
    after = net.moe.gate(feature(net,x))
    direct = torch.arange(k)
    if selected:
        direct = net.moe.gate.parents.cpu()
    if (direct.tolist()!=list(range(k))+selected or net.moe.n_experts!=k+len(selected)
            or digest(after)!=info['gate'] or digest(x)!=info['observations']):
        raise ValueError('Changed gate, observations or parent IDs')
    delta = check_gate(scores.cpu(),after.cpu(),direct)
    record = dict(stage=stage,before_k=k,k=net.moe.n_experts,selected=len(selected),
                  triggered=int(bool(selected)),before_gate=digest(scores),parent_delta=delta,
                  parameters=sum(p.numel() for p in net.parameters()),
                  head_steps=2000 if selected else 0,**info)
    return selected,screen,record


def train(tag,name,data_seed,seed,mode,trial,source='basinFit',device='cuda'):
    if name!='lorenz':
        raise ValueError('Expected Lorenz')
    group = key(name,data_seed,seed,mode,trial)
    folder,base = OUT/tag/group,OUT/source/group
    row, = rows(base/'training.csv')
    meta = dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial)
    if ('stress' not in row['arms'].split('_') or int(row['reset'])
            or any(row[k]!=str(v) for k,v in meta.items())):
        raise ValueError('Expected stress-selected transferred weights')
    meta.update(source=source,arms=row['arms'])
    net = model(base,name,device)
    x = dataset(name,data_seed).high.to(device).contiguous()
    if digest(x)!=row['observations'] or net.moe.n_experts!=int(row['k']):
        raise ValueError('Changed observations or base capacity')
    folder.mkdir(exist_ok=False,parents=True)
    lineage = list(range(net.moe.n_experts))
    original = net.moe.gate(feature(net,x)).cpu()
    records,splits = [],{}
    for stage in STAGES:
        selected,screen,record = step(net,x,stage,seed)
        lineage += [lineage[j] for j in selected]
        splits[stage] = selected
        table(folder/f'{stage}.csv',screen)
        records.append(dict(**meta,**record))
        print(group,stage,selected,record['k'],flush=True)
    save_state(folder/'final.pth',dict(**meta,parents=lineage,splits=splits,model=net.state_dict()))
    other = refined(folder,name,device)
    torch.testing.assert_close(other.state_dict(),net.state_dict(),atol=0,rtol=0)
    scores = other.moe.gate(feature(other,x))
    check_gate(original,scores.cpu(),torch.tensor(lineage))
    if digest(scores)!=records[-1]['gate'] or records[0]['gate']!=records[1]['before_gate']:
        raise ValueError('Refinement or reload changed routing')
    table(folder/'training.csv',records)


if __name__=='__main__':
    p = arguments()
    p.add_argument('--source',default='basinFit')
    p.add_argument('--device',default='cuda')
    torch.set_num_threads(1)
    train(**vars(p.parse_args()))
