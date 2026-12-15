"""Paired decoder experiments using the SPAN checkpoint archive."""
import argparse
import os
import subprocess
import sys

from report import rows,HERE


TAGS = ('slopeFit','slopeFlow','slopeFixed','slopeShape','slopeDraw','slopePair',
        'slopeJet','slopeJFlow','slopeJFixed','slopeJShape','slopeJDraw','slopeJPair',
        'slopeBias','slopeExample','slopeGate','slopePoint')
UPDATES = ('local','retain','guard')
JETS = ('firm','jet','identity','teacher')


def comparison(data_seed):
    """Only the stronger secant penalty was extended beyond the pilot cloud."""
    return JETS if str(data_seed)=='1' else ('firm',)


def jobs(tag,archive=None):
    for r in rows(HERE/'results/echo_merge_branches.csv'):
        if r['name'] not in ('lorenz','klein') or not int(r['changed']):
            continue
        args = tuple(r[k] for k in ('name','data_seed','seed','phase','trial'))
        if tag=='slopeGate':
            yield ('slope_gate.py',tag,*args)
        if tag.startswith('slopeJ'):
            if tag=='slopeJet':
                for arm in comparison(r['data_seed']):
                    yield ('slope_fit.py',tag,*args,arm)
            if tag=='slopeJFlow' and r['name']=='lorenz':
                yield ('slope_flow.py',tag,*args)
            if tag=='slopeJFixed' and r['name']=='lorenz' and r['phase']=='diffusion':
                yield ('slope_fixed.py',tag,*args)
            if tag=='slopeJPair' and r['name']=='lorenz' and r['phase']=='diffusion':
                yield ('slope_eval.py',tag,*args,'all')
            if ((tag=='slopeJShape' and r['name']=='klein') or
                    (tag=='slopeJDraw' and r['phase']=='diffusion')):
                for arm in comparison(r['data_seed']):
                    yield ('slope_eval.py',tag,*args,arm)
        if tag=='slopeFlow' and r['name']=='lorenz':
            yield ('slope_flow.py',tag,*args)
        if tag=='slopeBias' and r['name']=='lorenz':
            yield ('slope_bias.py',tag,*args)
        if tag=='slopePair' and r['name']=='lorenz' and r['phase']=='diffusion':
            yield ('slope_eval.py',tag,*args,'all')
        if tag=='slopeExample' and r['name']=='lorenz' and r['phase']=='diffusion':
            yield ('slope_example.py',tag,*args)
        if tag=='slopePoint' and r['name']=='lorenz' and r['phase']=='diffusion':
            yield ('slope_point.py',tag,*args)
        if tag=='slopeShape' and r['name']=='klein':
            for arm in UPDATES:
                yield ('slope_eval.py',tag,*args,arm)
        if tag=='slopeDraw' and r['phase']=='diffusion':
            for arm in (('head',*UPDATES) if r['name']=='lorenz' else UPDATES):
                yield ('slope_eval.py',tag,*args,arm)
        if tag=='slopeFixed' and r['name']=='lorenz' and r['phase']=='diffusion':
            yield ('slope_fixed.py',tag,*args)
        if tag=='slopeFit':
            for arm in UPDATES:
                yield ('slope_fit.py',tag,*args,arm)


def stem(item):
    return '_'.join(item[2:])


def run(only,dry_run,report):
    env = dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',
               MKL_NUM_THREADS='1',MPLBACKEND='Agg')
    def execute(job):
        args = [sys.executable,'-B',*job]
        print(*args,flush=True)
        if not dry_run:
            subprocess.run(args,cwd=HERE,env=env,check=True)
    for tag in only or TAGS:
        for job in jobs(tag):
            path = HERE/'out'/tag/stem(job)
            if not dry_run and (path.exists() or path.is_symlink()):
                raise FileExistsError(path)
            execute(job)
    if report:
        execute(('slope_report.py',))
        execute(('plot_slope.py',))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=TAGS)
    p.add_argument('--dry-run',action='store_true')
    p.add_argument('--report',action='store_true')
    run(**vars(p.parse_args()))
