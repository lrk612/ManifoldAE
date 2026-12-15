"""Diagnostic only: separate clipped PL failures from neural folds on two frozen charts."""
import math

import torch

from echo_merge import OUT,arguments,digest,key,load,source,starting
from echo_eval import install
from basin_fold import scan
from report import rows,table
import disk


def reason(r):
    # The mesh can fail its disk test even if every latent face is well oriented.
    bad = [c for c in ('components','euler','boundaries') if int(r[c])!=1]
    bad += [c for c in ('split_links','uncertain') if int(r[c])]
    if not int(r['disk']) and not bad:
        bad.append('nonmanifold')
    bad += [c for c in ('folds','degenerate','contacts') if int(r[c])]
    if int(r['pl_pass'])!=int(not bad):
        raise ValueError('Inconsistent PL status')
    return '+'.join(bad) or 'pass'


def validate(mesh,fold,ref,meta):
    for n in (192,384):
        for domain in ('A','U'):
            part = [r for r in mesh if int(r['n'])==n and r['domain']==domain]
            if sorted(int(r['expert']) for r in part)!=list(range(8)):
                raise ValueError('Missing or repeated chart')
            if n==192:
                for f in ('pass','pieces','folds','contacts','degenerate','uncertain'):
                    field = 'pl_pass' if f=='pass' else f
                    if sum(int(r[field]) for r in part)!=int(ref[f'{domain}_pl_{f}']):
                        raise ValueError('Changed archived PL evidence')
    if len(mesh)!=32 or sorted(int(r['expert']) for r in fold)!=list(range(8)):
        raise ValueError('Incomplete diagnostics')
    for r in mesh+fold:
        if any(str(r[k])!=str(v) for k,v in meta.items()):
            raise ValueError('Unpaired diagnostic')
    for r in mesh:
        if reason(r)!=r['reason'] or float(r['margin'])!=(.5 if r['domain']=='U' else 0.):
            raise ValueError('Wrong chart domain')
    for r in fold:
        if (int(r['grid'])!=384 or not math.isfinite(float(r['vertex_sigma_min'])) or
                not 0<=int(r['collision'])<=int(r['singular'])<=1 or int(r['probes'])!=16*81):
            raise ValueError('Incomplete neural search')
        if int(r['singular']) and not (float(r['sigma'])<1.e-8 and float(r['margin'])>-.5
                                      and float(r['left_det'])*float(r['right_det'])<0):
            raise ValueError('Unverified singular point')
        if int(r['collision']) and not (min(float(r['margin0']),float(r['margin1']))>-.5
                and float(r['x_distance'])>1.e-5 and float(r['z_distance'])<1.e-10
                and float(r['decoded_distance'])<1.e-8):
            raise ValueError('Unverified collision')


def metadata(src,trial):
    record, = rows(src/'branch.csv')
    info = dict(name='klein',data_seed=1,seed=11,mode='diffusion',trial=trial,k=8)
    if any(record[k]!=str(v) for k,v in info.items()):
        raise ValueError('Wrong merged model')
    return dict(**info,weight=record['weight'],observations=record['observations'],
                cohort='witness' if trial==3 else 'paired')


def run(tag,name,data_seed,seed,mode,trial):
    if (name,data_seed,seed,mode)!=('klein',1,11,'diffusion') or trial not in (3,7):
        raise ValueError('Expected the two archived Klein warnings')
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    src,dest = OUT/'echoMerge'/stem,OUT/tag/stem
    if any((dest/p).exists() for p in ('clip.csv','fold.csv')):
        raise FileExistsError(dest)
    meta = metadata(src,trial)
    net = load(src,starting(*args))
    x = source(name,data_seed).high.contiguous()
    if digest(x)!=meta['observations'] or install(net,x.double(),'metric')['weight']!=meta['weight']:
        raise ValueError('Changed observations or gate metric')
    mesh = []
    for n in (192,384):
        batch = disk.evaluate(net,name,n,margin=.5,seed=data_seed)
        mesh.extend({**meta,**r,'reason':reason(r)} for r in batch)
        print(stem,n,[(r['domain'],r['expert'],reason(r)) for r in batch if not r['pl_pass']],flush=True)
    with torch.enable_grad():
        fold = [{**meta,**r} for r in scan(net,*args,384)]
    ref, = rows(src/'geometry.csv')
    validate(mesh,fold,ref,meta)
    dest.mkdir(parents=True,exist_ok=True)
    table(dest/'clip.csv',mesh)
    table(dest/'fold.csv',fold)


def collect(root):
    result = dict(clip=[],clip_fold=[])
    for trial in (7,3):
        stem = key('klein',1,11,'diffusion',trial)
        src,dest = root/'echoMerge'/stem,root/'echoClip'/stem
        ref, = rows(src/'geometry.csv')
        mesh,fold = rows(dest/'clip.csv'),rows(dest/'fold.csv')
        validate(mesh,fold,ref,metadata(src,trial))
        result['clip'].extend(mesh)
        result['clip_fold'].extend(fold)
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
