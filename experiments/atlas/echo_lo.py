"""Rotation-aligned LO templates, for diagnosis only. No model or resimulation."""
import argparse
from math import isclose, isfinite
from pathlib import Path

import numpy as np
import torch

from report import HERE, rows, table


OUT = HERE/'out'
SHAPE = (10000,2,100,100)
PAIRS = [('train','train'),('val','train'),('test','train'),('test','tail'),('test','self')]


def diagnose(raw):
    """Fit a training template after removing one global phase per snapshot."""
    if raw.shape!=SHAPE:
        raise ValueError(f'Expected {SHAPE}, got {raw.shape}')
    train = np.arange(4096)*5999//4095
    scale_ids = torch.linspace(0,5999,2048).long().numpy()
    hold = torch.linspace(0,1999,1000).long().numpy()
    ids = dict(train=train,val=6000+hold,test=8000+hold,tail=np.arange(5400,6000))
    ids['self'] = ids['test']  # Diagnostic only, fitted on the same 1,000 test fields.

    def fields(index):
        u,v = raw[index].astype(np.float32,copy=False).reshape(-1,2,width).transpose(1,0,2)
        return u.astype(np.complex128)+1j*v.astype(np.float64)

    width = int(np.prod(raw.shape[2:]))
    ref = fields(3000)[0]  # t=60 lies in the 4,096 selected training frames.
    angles = np.empty(len(raw))
    for i in range(0,len(raw),32):
        z = fields(slice(i,i+32))
        dot = (z*ref.conj()).sum(1)
        if not np.isfinite(dot).all() or (abs(dot)==0).any():
            raise ValueError('Undefined phase reference')
        angles[i:i+32] = np.angle(dot)
    speed = float(np.median(np.diff(np.unwrap(angles)))/.02)

    def blocks(indices,rotate=True):
        for start in range(0,len(indices),32):
            sel = indices[start:start+32]
            z = fields(sel)
            yield z*np.exp(-1j*angles[sel,None]) if rotate else z

    # The two real channels have a common RMS scale. Complex squared errors
    # include both channels, so the factor of two cancels in all error ratios.
    center = sum(z.sum(0) for z in blocks(scale_ids,False))/len(scale_ids)
    var = sum((abs(z-center)**2).sum() for z in blocks(scale_ids,False))/(width*len(scale_ids))
    if not var>0:
        raise ValueError('Constant field')
    templates = {key:sum(a.sum(0) for a in blocks(ids[key]))/len(ids[key])
                 for key in ('train','tail','self')}
    scores = []
    for split,key in PAIRS:
        mean = templates[key]
        total = amplitude = 0.
        for a in blocks(ids[split]):
            total += (abs(a-mean)**2).sum()
            amplitude += ((abs(a)-abs(mean))**2).sum()
        norm = len(ids[split])*width*var
        # |a-b|² = (|a|-|b|)² + 2|a||b|(1-cos(delta phase)).
        phase = max(total-amplitude,0.)
        scores.append(dict(name='lo',split=split,template=key,n_fit=len(ids[key]),
                           n_eval=len(ids[split]),reference_frame=3000,omega_median=speed,
                           scale=np.sqrt(var/2),nrmse=np.sqrt(total/norm),
                           amplitude_nrmse=np.sqrt(amplitude/norm),phase_nrmse=np.sqrt(phase/norm),
                           phase_fraction=phase/total if total else 0.))
    return scores


def run(tag,name,archive):
    path = OUT/tag/name/'scores.csv'
    if path.exists():
        raise FileExistsError(path)
    raw = np.load(archive/'data/raw/lo.npy',mmap_mode='r',allow_pickle=False)
    scores = diagnose(raw)
    path.parent.mkdir(parents=True,exist_ok=True)
    table(path,scores)


def collect(root,out):
    path = root/'echoLo/lo/scores.csv'
    records = rows(path)
    if [(r['split'],r['template']) for r in records]!=PAIRS:
        raise ValueError(f'Incomplete LO diagnostics: {path}')
    for r in records:
        total,amp,phase,share,scale = (float(r[k]) for k in
            ('nrmse','amplitude_nrmse','phase_nrmse','phase_fraction','scale'))
        if (r['name']!='lo' or int(r['reference_frame'])!=3000
                or int(r['n_fit'])!={'train':4096,'tail':600,'self':1000}[r['template']]
                or int(r['n_eval'])!=(4096 if r['split']=='train' else 1000)
                or not all(isfinite(v) for v in (total,amp,phase,share,scale,float(r['omega_median'])))
                or scale<=0 or min(total,amp,phase)<0 or not 0<=share<=1
                or not isclose(total**2,amp**2+phase**2,abs_tol=1.e-14)
                or not isclose(phase**2,share*total**2,abs_tol=1.e-14)):
            raise ValueError(f'Invalid LO decomposition: {r}')
    out['lo'] = records


if __name__=='__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('tag')
    cli.add_argument('name',choices=['lo'])
    cli.add_argument('--archive',type=Path,required=True)
    run(**vars(cli.parse_args()))
