"""Reconcile Soft routing controls, geometric audits and normal field screens."""
import argparse
from pathlib import Path

from domain_report import SURFACES,compare
from implicit_report import differential,grid,numeric
from probe_report import one
from report import HERE,NAMES,rows,table
from transport_report import geometry,reconstruction,sampling


def transfer(root):
    base = rows(HERE/'results/compact_transfer.csv')
    new = rows(root/'studyAN/transfer.csv')
    if len(base)!=len(new) or len(base)!=17:
        raise ValueError('Missing derivative controls.')
    for ref,row in zip(base,new):
        compare(ref,row,'name tag basis excluded K directions n overlap')
        numeric({k:v for k,v in row.items() if k not in ('tag','basis')})
        if (int(row['soft_bad'])!=int(row['branch_bad'])+int(row['added'])-int(row['removed'])
                or float(row['product_max'])>1.e-8):
            raise ValueError('Inconsistent derivative controls.')
        yield dict(mode='raw',**ref)
        yield dict(mode='frozen',**row)


def checked(q,name,seed):
    if (q['name'],int(q['seed']))!=(name,seed) or '' in q.values():
        raise ValueError('Model mismatch or missing result.')
    numeric({k:v for k,v in q.items() if k!='mode'})


def collect(root,dest):
    def reference(s):
        return rows(HERE/'results'/('implicit_'+s+'.csv'))
    old = {(r['name'],int(r['seed'])):r for r in reference('sample')}
    original = {(r['name'],int(r['seed'])):r for r in reference('guard') if float(r['scale'])==1.}
    audits,control,fields,noise = [],[],[],[]
    for name in SURFACES:
        for seed in (1,2,3):
            tag = f'{name}{seed}'
            base,raw = old[name,seed],original[name,seed]
            path = root/'studyAJ'/tag
            sample,score,mesh,dense = [one(path,k) for k in ('sample','scores','mesh','dense')]
            for row in (sample,score,mesh,dense):
                if '' in row.values():
                    raise ValueError('Missing metric.')
                numeric({k:v for k,v in row.items() if k!='mode'})
            sampling(sample,name,seed,{'v_after':base['v_before']})
            reconstruction(score,base)
            geo = geometry(mesh)
            differential(geo,base)
            compare(geo,base,'mesh_edges mesh_active mesh_sites mesh_overlap_sites mesh_triple_points '
                    'mesh_ordered_pairs mesh_ordered_triples mesh_samples')
            checked(dense,name,seed)
            compare(dense,raw,'n ordered_pairs')
            grid(dict(grid=384,**dense))
            if dense['mode']!='fit' or int(dense['degree'])<=0 or float(mesh['match'])>1.e-10:
                raise ValueError('Wrong routing or endpoint.')
            audits.append(dict(mode='fit',**sample,**score,**geo,
                               **{'dense_'+k:dense[k] for k in 'n degree ordered_pairs outside worst minimum'.split()}))

            folder = root/'studyAK'/tag
            frozen = geometry(one(folder,'frozen'))
            numeric(frozen)
            differential(frozen,base)
            compare(frozen,raw,'mesh_overlap mesh_domain_bad mesh_domain_max mesh_domain_p95',1.e-8)
            plain,supported = rows(folder/'control.csv')
            compare(plain,supported,'hard hard_w1',1.e-8)
            fitted = dict(geo,mesh_overlap=geo['mesh_overlap_sites'])
            for mode,r,stats in [('raw',plain,raw),('frozen',supported,frozen),
                                 ('fit',dict(mode='fit',**sample,**score),fitted)]:
                checked(r,name,seed)
                if (r['mode']!=mode or any(int(r[k+'_w1_finite'])!=5000 for k in ('soft','hard'))
                        or max(float(r[k]) for k in ('soft_check','noisy_check'))>5.e-5):
                    raise ValueError('Incomplete generation or inconsistent Soft output.')
                control.append({**{k:r[k] for k in plain},**{k:stats[k] for k in frozen}})

            batch = rows(root/'studyAL'/tag/'field.csv')
            if [float(q['band']) for q in batch]!=[1.,3.,6.]:
                raise ValueError('Incomplete band screen.')
            for q in batch:
                checked(q,name,seed)
                compare(q,dense,'n ordered_pairs')
                grid(dict(grid=384,**q))
                fields.append(q)
    for name in NAMES:
        batch = rows(root/'studyAM2'/(name+'.csv'))
        if [(float(q['noise']),float(q['band'])) for q in batch]!=[
                (v,b) for v in (0.,.0001,.01) for b in (1.,3.,6.)]:
            raise ValueError('Incomplete noise comparison.')
        for q in batch:
            checked(q,name,1)
            if int(q['n'])!=4096 or int(q['d'])!=(1 if name=='circle' else 2) or not float(q['before'])>0:
                raise ValueError('Invalid evaluation set.')
            noise.append(q)
    dest.mkdir(exist_ok=True,parents=True)
    for key,batch in [('audit',audits),('control',control),('field',fields),('noise',noise),
                      ('transfer',list(transfer(root)))]:
        table(dest/('mix_'+key+'.csv'),batch)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    p.add_argument('--dest',type=Path,default=HERE/'results')
    cfg = p.parse_args()
    collect(cfg.root,cfg.dest)
