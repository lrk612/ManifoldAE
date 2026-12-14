"""Collect orientation and held-out sign tests with all mesh resolutions kept separate."""
import argparse
from pathlib import Path

from domain_report import SURFACES,compare
from report import HERE,rows,table


def collect(root,dest):
    results,charts,training = [],[],[]
    for group,mode,values in [('orientR','points',(0,.35,.65)),('ringS','probes',(.35,.65)),
                              ('tempS','temperature',(4,3,2,1))]:
        for name in SURFACES:
            K = dict(sphere=4,mobius=16,torus=8,klein=8)[name]
            ref = None
            for v in values:
                folder = root/group/name/f'{v:g}'
                meta = dict(name=name,mode=mode,value=v)
                score, = rows(folder/'scores.csv')
                if int(score['active'])!=K or not float(score['soft_check'])<=5.e-5:
                    raise ValueError('Missing chart or incorrect Soft.')
                row = dict(**meta,**score)
                if mode!='temperature':
                    if v:
                        info = rows(folder/'fit.csv')
                        if sorted(int(r['expert']) for r in info)!=list(range(K)):
                            raise ValueError('Missing fit.')
                        training.extend(dict(**meta,**r) for r in info)
                    sample, = rows(folder/'sample.csv')
                    if abs(float(sample['restored'])-float(score['hard']))>1.e-6:
                        raise ValueError('Restored model mismatch.')
                    if not float(sample['noisy_check'])<=5.e-5:
                        raise ValueError('Noisy mixture mismatch.')
                    for key in ('soft_w1','hard_w1'):
                        if not sample[key] or int(sample[key+'_finite'])!=5000:
                            raise ValueError('Missing generated samples.')
                    mesh, = rows(folder/'mesh.csv')
                    if not float(mesh['jvp_check'])<=1.e-8:
                        raise ValueError('Unexpected Soft derivative.')
                    if ref is not None:
                        compare(ref,mesh,'edges sites overlap_sites')
                    ref = mesh
                    row.update(sample)
                    row.update({'mesh_'+k:v for k,v in mesh.items()})
                for n in ([192] if mode=='temperature' else [192,384]):
                    cells = rows(folder/('sign.csv' if n==192 else 'sign384.csv'))
                    for kind in ('A','U'):
                        batch = [r for r in cells if r['domain']==kind]
                        if sorted(int(r['expert']) for r in batch)!=list(range(K)):
                            raise ValueError('Incomplete disk checks.')
                        if any(int(r['n'])!=n or int(r['uncertain_frame']) for r in batch):
                            raise ValueError('Unresolved orientation.')
                        key = f'{kind}{n}_'
                        for col in ('pl_pass','folds','reverse','contacts'):
                            row[key+col] = sum(int(r[col]) for r in batch)
                        row[key+'min'] = min(float(r['smallest']) for r in batch)
                    charts.extend(dict(**meta,**r) for r in cells)
                results.append(row)
    for key,records in [('summary',results),('cells',charts),('training',training)]:
        table(dest/f'orientation_{key}.csv',records)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    cfg = p.parse_args()
    collect(cfg.root,HERE/'results')
