"""Serial Echo experiments after basin_run.py. Use --only for selected task groups."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

from report import rows

HERE = Path(__file__).resolve().parent
TAGS = ('echoProbe','echoFlow','echoShape','echoDraw','echoHead','echoTime','echoCase',
        'echoDense','echoFirstEval','echoFirstGen','echoSecondEval','echoSecondGen',
        'echoHold','echoNoise','echoFine','echoThirdEval','echoThirdGen',
        'echoMerge','echoMergeGen','echoMotion','echoMetricFine','echoClip','echoMargin',
        'echoSelective','echoSeries','echoField','echoBasis','echoLo','echoCoverage')


def heads(root,cases,preview):
    from basin_scan import winners
    if preview:
        archive = rows(HERE/'results/basin_scores.csv')
    for name,data,seed,mode in cases:
        group = f'{name}_{data}_{seed}'
        if preview:
            scores = [r for r in archive if (r['name'],int(r['data_seed']),int(r['seed']))==(name,data,seed)]
        else:
            scores = rows(root/'basinScan'/group/'scores.csv')
        selected = winners(scores,mode)
        trials = [selected['stress']]
        if (name,seed,mode)==('klein',11,'diffusion'):
            trials.append(selected['local'])
        for index in dict.fromkeys(trials):
            yield name,data,seed,mode,index


def followup(tag,args,read):
    name,_,_,mode,_ = args
    if tag=='echoMerge':
        yield 'echo_merge.py',tag,*args
        return
    if tag=='echoClip':
        if args[:4]==('klein',1,11,'diffusion'):
            yield 'echo_clip.py',tag,*args
        return
    if tag in ('echoMargin','echoSelective'):
        if name=='lorenz' or args[:4]==('klein',1,11,'diffusion'):
            yield 'echo_margin.py',tag,*args
        return
    if tag=='echoMetricFine':
        if name=='klein':
            yield 'echo_metric_fine.py',tag,*args
        return
    if tag=='echoMergeGen':
        if mode=='diffusion' and any(int(r['changed']) for r in read('echoMerge',args)):
            yield 'echo_merge.py',tag,*args,'--generate'
        return
    if tag=='echoMotion':
        if name!='lorenz' and args!=('klein',1,11,'diffusion',3):
            yield 'echo_motion.py',tag,*args
        return
    if tag in ('echoHead','echoFine'):
        if tag=='echoHead' or name=='klein':
            yield 'echo_head.py' if tag=='echoHead' else 'echo_stress.py',tag,*args
        return
    if tag=='echoDense' or tag.startswith('echoSecond'):
        if name!='klein':
            return
        if not any(r['arm']=='ring' and r.get('before') and float(r['before'])<.25
                   for r in read('echoHead',args)):
            return
        if tag=='echoDense':
            yield 'echo_dense.py',tag,*args
            return
        source = 'echoDense'
    else:
        if tag.startswith('echoThird')!=(name=='lorenz'):
            return
        source = 'echoHead'
    generate = tag.endswith('Gen')
    if generate and mode!='diffusion':
        return
    if any(int(r['changed']) for r in read(source,args)):
        flags = ('--generate',) if generate else ()
        yield 'echo_head_eval.py',tag,*args,'--root',source,*flags


def schedule(root,only=None,preview=False,source_dir=None):
    from basin_report import CASES,MODES,SEEDS
    cases = [(n,d,s,m) for n,d,_ in CASES for s in SEEDS for m in MODES]
    models = archive = None
    # Only previews can use the published table. The actual dependencies are
    # read after the corresponding training subprocess has finished.
    def read(source,args):
        nonlocal archive
        stem = '_'.join(map(str,args))
        if source=='echoMerge':
            if preview:
                return [r for r in rows(HERE/'results/echo_merge_training.csv') if r['stem']==stem]
            return rows(root/source/stem/'training.csv')
        arms = ('center','ring') if source=='echoHead' else ('dense','buffer')
        if preview:
            if archive is None:
                archive = rows(HERE/'results/echo_head_training.csv')
            batch = [r for r in archive if r['stem']==stem and r['arm'] in arms]
        else:
            batch = rows(root/source/stem/'training.csv')
        if {r['arm'] for r in batch}!=set(arms) or any(
                '_'.join(r[k] for k in ('name','data_seed','seed','mode','trial'))!=stem for r in batch):
            raise ValueError(f'Unexpected {source} training records for {stem}')
        return batch

    for tag in TAGS:
        if only and tag not in only:
            continue
        if tag in ('echoSeries','echoField','echoBasis','echoLo','echoCoverage'):
            if source_dir is None:
                if only:
                    raise ValueError('The transfer groups require --archive')
                continue
            if tag=='echoLo':
                yield 'echo_lo.py',tag,'lo','--archive',str(source_dir)
                continue
            from timeseries.data import GROUP
            for name in (GROUP if tag=='echoSeries' else ('lo','ks','cylinder','fhn_stable')):
                if tag=='echoBasis':
                    for seed in SEEDS:
                        for mode in MODES:
                            yield 'echo_basis.py',tag,name,seed,mode,'--archive',str(source_dir)
                    continue
                script = {'echoSeries':'echo_series.py','echoField':'echo_field.py',
                          'echoCoverage':'echo_coverage.py'}[tag]
                yield script,tag,name,'--archive',str(source_dir)
        elif tag=='echoCase':
            yield 'echo_case.py',tag
        elif tag in ('echoProbe','echoFlow','echoShape','echoDraw','echoTime','echoHold','echoNoise'):
            for args in cases:
                flow = args[0]=='lorenz'
                if tag=='echoProbe':
                    for base in (('refined','island','stress') if flow else ('stress',)):
                        yield 'echo_probe.py',tag,*args,base
                    continue
                base = 'refined' if flow else 'stress'
                if tag==('echoFlow' if flow else 'echoShape'):
                    yield 'echo_eval.py',tag,*args,base
                elif tag=='echoHold' and flow:
                    yield 'echo_hold.py',tag,*args,base
                elif args[-1]=='diffusion':
                    if tag=='echoDraw':
                        yield 'echo_eval.py',tag,*args,base,'--generate'
                    elif tag=='echoTime' or (tag=='echoNoise' and flow):
                        yield 'echo_time.py' if tag=='echoTime' else 'echo_noise.py',tag,*args,base
        else:
            if models is None:
                models = list(heads(root,cases,preview))
            for args in models:
                yield from followup(tag,args,read)


def target(root,job):
    path = root/job[1]
    if job[1] in ('echoSeries','echoField','echoLo','echoCoverage'):
        return path/job[2]
    if job[1]=='echoBasis':
        return path/'_'.join(map(str,job[2:5]))
    if job[1]=='echoCase':
        return path/'case.csv'
    stem = '_'.join(map(str,job[2:7]))
    return path/(stem+'.csv' if job[1] in ('echoProbe','echoHold') else stem)


def run(only=None,dry_run=False,report=False,archive=None):
    env = dict(os.environ,OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',OMP_NUM_THREADS='1',
               MPLBACKEND='Agg')
    def execute(job):
        cmd = [sys.executable,'-B',*map(str,job)]
        print(*cmd,flush=True)
        if not dry_run:
            subprocess.run(cmd,cwd=HERE,env=env,check=True)
    root = HERE/'out'
    for job in schedule(root,only,dry_run,archive):
        dest = target(root,job)
        if not dry_run and (dest.exists() or dest.is_symlink()):
            raise FileExistsError(dest)
        execute(job)
    if report:
        execute(('echo_report.py',))
        execute(('plot_echo.py',))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--only',nargs='+',choices=TAGS,help='Use earlier stages already present in out.')
    p.add_argument('--archive',type=Path,help='Include transfer experiments using these read-only data and logs.')
    p.add_argument('--dry-run',action='store_true',help='Preview published training choices without writing files.')
    p.add_argument('--report',action='store_true',help='Refresh the report tables and figures after all tasks.')
    run(**vars(p.parse_args()))
