"""Replay the diagnostics and the decoder controls after echo_run.py."""
import argparse
from pathlib import Path
import os
import subprocess
import sys

from report import HERE,rows

FIELDS = ('ks','cylinder','fhn_stable','lo')
TAGS = ('spanField','spanHead','spanFlow','spanDraw','spanInverse','spanCylinder','spanSample',
        'spanTransfer','spanParity','spanApply','spanControl','spanOnly')


def jobs(tag,archive):
    if tag in ('spanCylinder','spanParity'):
        if archive is None:
            raise ValueError('Supply --archive for the test trajectory')
        script = 'span_cylinder.py' if tag=='spanCylinder' else 'span_parity.py'
        yield (script,tag,'cylinder','--archive',str(archive))
        return
    if tag in ('spanField','spanDraw'):
        if archive is None:
            raise ValueError('Supply a read-only --archive to test the fields')
        for seed in ('11','17','23'):
            for phase in (('diffusion','clean') if tag=='spanField' else ('frozen','collar','replay')):
                for name in FIELDS:
                    script = 'span_field.py' if tag=='spanField' else 'span_draw.py'
                    yield (script,tag,name,seed,phase,'--archive',str(archive))
        return
    for r in rows(HERE/'results/echo_merge_branches.csv'):
        args = tuple(r[k] for k in ('name','data_seed','seed','phase','trial'))
        if tag=='spanHead' and r['name']=='klein':
            yield ('span_head.py',tag,*args)
        if tag=='spanInverse' and r['name']=='klein' and int(r['changed']):
            for arm in ('anchor','patch'):
                yield ('span_inverse.py',tag,*args,arm)
        if tag=='spanSample' and r['name']=='klein' and r['phase']=='diffusion' and int(r['changed']):
            for arm in ('head','anchor','patch'):
                yield ('span_sample.py',tag,*args,arm)
        if tag=='spanFlow' and r['name']=='lorenz' and r['phase']=='diffusion':
            yield ('span_flow.py',tag,*args)
        if tag=='spanTransfer' and r['name']=='lorenz':
            yield ('span_transfer.py',tag,*args)
        if tag=='spanControl' and r['name'] in ('klein','lorenz') and int(r['changed']):
            yield ('span_control.py',tag,*args)
        if tag=='spanOnly' and r['phase']=='diffusion' and r['name'] in ('klein','lorenz') and int(r['changed']):
            yield ('span_only.py',tag,*args)
        if tag=='spanApply' and r['name']=='lorenz' and r['phase']=='diffusion':
            yield ('span_apply.py',tag,*args)


def stem(job):
    if job[1] in ('spanCylinder','spanParity'):
        return job[2]
    return '_'.join(job[2:5] if job[1] in ('spanField','spanDraw') else job[2:])


def run(only,archive,dry_run,report):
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
            if not dry_run and (path.is_symlink() or path.exists()):
                raise FileExistsError(path)
            execute(job)
    if report:
        execute(('span_report.py',))
        execute(('plot_span.py',))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=TAGS)
    p.add_argument('--archive',type=Path)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--report',action='store_true')
    run(**vars(p.parse_args()))
