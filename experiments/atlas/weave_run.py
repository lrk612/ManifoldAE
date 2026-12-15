"""Recalibrate fixed chart models from the SLOPE and ECHO archives."""
import argparse
import os
import subprocess
import sys

from report import HERE,rows
from slope_run import stem as common
from weave_fit import POLICIES


TAGS = ('weaveStudy','weaveContact','weaveFlow','weaveDraw','weaveShape','weaveParts','weaveRoots',
        'weaveUnion','weaveRecon','weaveField','weaveSeries','weaveTail','weaveBias')


def stem(item):
    return common(item[:item.index('--archive')] if '--archive' in item else item)


def jobs(tag,archive=None):
    if tag not in TAGS:
        raise ValueError(tag)
    if tag in ('weaveSeries','weaveField'):
        if not archive:
            raise ValueError('Specify the read-only data archive with --archive')
        if tag=='weaveField':
            for name in ('lo','ks','cylinder','fhn_stable'):
                for seed in ('11','17','23'):
                    for mode in ('diffusion','clean'):
                        yield ('weave_field.py',tag,name,seed,mode,'--archive',str(archive))
        else:
            from timeseries.data import GROUP
            for name in GROUP:
                yield ('weave_series.py',tag,name,'--archive',str(archive))
        return
    for r in rows(HERE/'results/echo_merge_branches.csv'):
        args = tuple(r[k] for k in ('name','data_seed','seed','phase','trial'))
        if tag=='weaveStudy':
            yield ('weave_study.py',tag,*args)
        if tag=='weaveRecon':
            yield ('weave_recon.py',tag,*args)
        if tag=='weaveContact' and r['name']=='lorenz':
            yield ('weave_contacts.py',tag,*args)
        if tag=='weaveFlow' and r['name']=='lorenz':
            yield ('weave_flow.py',tag,*args)
        if tag=='weaveShape' and r['name']!='lorenz':
            yield ('weave_shape.py',tag,*args)
        if tag=='weaveParts' and r['name']=='lorenz':
            yield ('weave_parts.py',tag,*args)
        if tag=='weaveUnion' and r['name']=='lorenz':
            yield ('weave_union.py',tag,*args)
        if tag=='weaveTail' and r['name']=='lorenz':
            yield ('weave_tail.py',tag,*args)
        if tag=='weaveBias' and r['name']=='lorenz':
            yield ('weave_bias.py',tag,*args)
        if tag=='weaveRoots' and r['name']=='lorenz':
            yield ('weave_roots.py',tag,*args)
        if tag=='weaveDraw' and r['phase']=='diffusion' and r['cohort']=='paired':
            for policy in POLICIES:
                yield ('weave_draw.py',tag,*args,policy)


def run(only,dry_run,report,archive=None):
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    def execute(job):
        args = [sys.executable,'-B',*job]
        print(*args,flush=True)
        if not dry_run:
            subprocess.run(args,cwd=HERE,env=env,check=True)
    for tag in only or TAGS:
        for job in jobs(tag,archive):
            path = HERE/'out'/tag/stem(job)
            if not dry_run and (path.exists() or path.is_symlink()):
                raise FileExistsError(path)
            execute(job)
    if report:
        execute(('weave_report.py',))
        execute(('plot_weave.py',))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=TAGS)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--report',action='store_true')
    p.add_argument('--archive',help='Read-only data and v7 checkpoint directory')
    run(**vars(p.parse_args()))
