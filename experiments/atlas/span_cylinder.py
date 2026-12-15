"""Replay Cylinder test frames at native solver steps, with the frozen field atlases."""
import argparse
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import torch
from torch.nn.functional import interpolate

from pilot import OUT,ROOT
from span_field import basis,fields,load,digest,restore,risk_fit,predict,band,support,rows,table


RATES = (1,2,4,8)
COUNT = 99*8+1


def variant(source):
    """Change host output scheduling only. Preserve every kernel and the full loop."""
    edits = [
        ('const bool save = k >= burn && (k - burn) % stride == 0;',
         'const int start = burn + (samples - 100) * stride;\n'
         '            const int spacing = k < start ? stride : stride / 8;\n'
         '            const bool save = k >= burn && (k - burn) % spacing == 0;'),
        ('if (save) {','if (save && k >= start) {'),
        ('const int completed = 1 + (k - burn) / stride;',
         'const int completed = 1 + (k - start) / spacing;'),
        ('completed == samples','completed == 793'),
        ("<< '/' << samples","<< '/' << 793")]
    for old,new in edits:
        if source.count(old)!=1:
            raise ValueError(f'Unrecognized cylinder_lbm.cu near {old}')
        source = source.replace(old,new)
    return source


def read_tail(path,count=COUNT):
    # Same CPU bilinear interpolation as data.prepare.cylinder_fields.
    size = 2*380*180
    if path.stat().st_size!=count*size*4:
        raise ValueError('Incomplete solver output')
    result = torch.empty(count,2,200,100,dtype=torch.float32)
    with path.open('rb') as stream:
        for dest in result.split(32):
            raw = np.fromfile(stream,np.float32,count=len(dest)*size)
            velocity = torch.from_numpy(raw.reshape(-1,2,380,180))
            dest.copy_(interpolate(velocity,size=(200,100),mode='bilinear',align_corners=False))
    return result


def simulate():
    if not torch.cuda.is_available():
        raise RuntimeError('Cylinder requires a visible CUDA device')
    nvcc = os.environ.get('NVCC') or shutil.which('nvcc') or '/usr/local/cuda-12.1/bin/nvcc'
    major,minor = torch.cuda.get_device_capability()
    with tempfile.TemporaryDirectory(dir=OUT,prefix='cylinder_') as folder:
        work = Path(folder)
        source,binary,output = (work/p for p in ('tail.cu','tail','tail.bin'))
        source.write_text(variant((ROOT/'data/cylinder_lbm.cu').read_text(encoding='utf8')),encoding='utf8')
        subprocess.run([nvcc,'-O3','-std=c++17',f'-arch=sm_{major}{minor}','--fmad=false',
                        source,'-o',binary],check=True)
        # Keep the original initial condition, burn, 500 samples and 200-step stride.
        subprocess.run([binary,output,'500','50000','200','0.0'],check=True)
        return read_tail(output)


def pair(dense,reference):
    if (len(dense)!=COUNT or dense[::8].shape!=reference.shape or dense.dtype!=reference.dtype
            or not torch.isfinite(dense).all()):
        raise ValueError('Invalid native trajectory')
    diff = (dense[::8]-reference).abs()
    if not torch.equal(dense[::8],reference):
        raise ValueError(f'Cylinder test frames differ, max absolute error {float(diff.max())}')
    return dict(coarse=digest(reference),dense=digest(dense),coarse_max_abs=float(diff.max()))


def measure(scores,err,y,factor,alpha):
    """Subsample a single prediction pass, preserving all common endpoints."""
    if not 0<alpha<=1:
        raise ValueError('Expected a positive score calibration no larger than one')
    s = scores*alpha
    if not torch.equal(s.argmax(1),scores.argmax(1)):
        raise ValueError('Scaling changed a frame owner')
    for rate in RATES:
        step = 8//rate
        z,e,p = s[::step],err[::step],y[::step]
        info = support(z,e)
        chosen = z.argmax(1)
        i = torch.where(chosen[1:]!=chosen[:-1])[0]
        u,v = chosen[i],chosen[i+1]
        # Decode both experts on each side of the very same native-time interval.
        gap = torch.stack([(p[j,u]-p[j,v]).square().mean(-1).sqrt()*factor
                           for j in (i,i+1)]).amax(0)
        yield dict(rate=rate,dt=200//rate,owner=digest(chosen),candidates=digest(band(z)),
                   gap_max=float(gap.max()) if len(i) else None,**info)


def check_coarse(info,ref):
    keys = ('frames','switches','both_ok','inside','safe','overlap','double_ok',
            'covered','failed','unavailable','owner','candidates')
    if any(str(info[key])!=ref[key] for key in keys):
        raise ValueError('Original frames disagree with spanField')


@torch.no_grad()
def run(tag,name,archive):
    path = OUT/tag/name/'summary.csv'
    if path.exists():
        raise FileExistsError(path)
    raw = np.load(archive/'data/raw/cylinder.npy',mmap_mode='r',allow_pickle=False)
    if raw.shape!=(500,2,200,100) or raw.dtype!=np.float32:
        raise ValueError('Invalid cylinder.npy')
    dense = simulate()
    audit = pair(dense,torch.from_numpy(raw[400:].copy()))
    print('Native test frames matched',audit,flush=True)

    train,seq,factor,_,root = fields(name,archive,'cuda')
    stats = load(root/'normalization.pth')
    center,scale = (stats[key].to('cuda') for key in ('center','scale'))
    full = (dense.flatten(1).to('cuda')-center)/scale
    if not torch.equal(full[::8],seq):
        raise ValueError('Different field normalization')
    p = basis(train)
    c = math.sqrt(64/train.size(1))
    x = (train.cpu()@p*c).contiguous().to('cuda')
    del train,dense
    p = p.to('cuda')
    obs = full@p*c
    ids = dict(trajectory=digest(seq),observations=digest(x),projection=digest(p))
    records = []
    for seed in (11,17,23):
        stem = f'{name}_{seed}_diffusion'
        folder = OUT/'echoBasis'/stem
        refs = rows(folder/'scores.csv')
        controls = [r for r in rows(OUT/'spanField'/stem/'scores.csv') if r['arm']=='frozen']
        if sorted(int(r['k']) for r in refs)!=[2,4] or len(controls)!=4:
            raise ValueError(f'Incomplete field models for {stem}')
        for ref in refs:
            k = int(ref['k'])
            net = restore(folder,ref,'cuda')
            # Reconstruct the saved run's deterministic training metric, no updates.
            w = risk_fit(net,x)
            meta = dict(name=name,seed=seed,phase='diffusion',k=k,weight=digest(w),**ids)
            if any(str(v)!=ref[key] for key,v in meta.items()):
                raise ValueError(f'Unpaired echoBasis {stem} K{k}')
            logits,y = predict(net,obs,w)
            # Evaluate full native-field errors, including the projection residual.
            err = torch.cat([((out@p.T)/c-v[:,None]).square().mean(-1).sqrt()*factor
                             for out,v in zip(y.split(32),full.split(32))])
            for label in ('original','fitted'):
                control, = [r for r in controls if int(r['k'])==k and r['gate']==label]
                alpha = float(control['alpha'])
                if (any(str(v)!=control[key] for key,v in meta.items()) or
                        label=='original' and alpha!=1.):
                    raise ValueError(f'Unpaired spanField {stem} K{k}')
                group = list(measure(logits,err,y,factor,alpha))
                check_coarse(group[0],control)
                records.extend(dict(**meta,**audit,arm='frozen',gate=label,alpha=alpha,**r)
                               for r in group)
                print(stem,k,label,[(r['safe'],r['switches']) for r in group],flush=True)
    path.parent.mkdir(parents=True,exist_ok=True)
    table(path,records)


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('name',choices=['cylinder'])
    cli.add_argument('--archive',type=Path,required=True)
    torch.set_num_threads(1)
    run(**vars(cli.parse_args()))
