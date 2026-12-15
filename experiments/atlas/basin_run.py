"""Run after the original Phase 1 and independent chordFit training jobs."""
import argparse
import os
import subprocess
import sys

for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[var] = '1'
os.environ['MPLBACKEND'] = 'Agg'

from basin_report import CASES,SEEDS,MODES,HERE,rows,winners


def schedule(n,d,s,pool):
    for mode in MODES:
        selected = winners(pool,mode)
        for i in dict.fromkeys(selected.values()):
            args = (n,d,s,mode,i)
            yield 'basin_fit.py','basinFit',*args
            yield 'basin_eval.py','basinFlow' if n=='lorenz' else 'basinShapes',*args
            if n!='lorenz':
                yield 'basin_eval.py','basinEdges',*args,'--edges'
            if n in ('torus','klein','mobius'):
                yield 'basin_fold.py','basinFold',*args
            if mode=='diffusion':
                yield 'basin_eval.py','basinDraw',*args,'--generate'
        if n=='lorenz':
            args = (n,d,s,mode,selected['local'])
            yield 'basin_fit.py','basinReset',*args,'--reset'
            yield 'basin_eval.py','basinResetFlow',*args,'--root','basinReset'
            args = (n,d,s,mode,selected['stress'])
            yield 'basin_refine.py','basinRefine',*args
            yield 'basin_compare.py','basinCompare',*args
            yield 'basin_bridge.py','basinBridge',d,s,selected['stress'],mode
            if mode=='diffusion':
                yield 'basin_compare.py','basinRefDraw',*args,'--generate'
        yield 'basin_exposure.py','basinExposure',n,d,s,mode
        # The second initialization on Klein only replays a documented failure.
        trials = [selected['stress']]
        if n=='klein' and s==11 and mode=='diffusion':
            trials.append(selected['local'])
        for i in dict.fromkeys(trials):
            args = (n,d,s,mode,i)
            yield 'basin_tangent.py','basinTangent',*args
            yield 'basin_tangent_eval.py','basinDerivative',*args
            if n in ('klein','torus','mobius'):
                yield 'basin_tangent_eval.py','basinJetFold',*args,'--fold'
            if mode=='diffusion':
                yield 'basin_tangent_eval.py','basinJetDraw',*args,'--generate'
            if n=='klein':
                yield 'basin_tangent.py','basinTail',*args,'--tail'
                extra = (*args,'--root','basinTail')
                yield 'basin_tangent_eval.py','basinTailFold',*extra,'--fold'
                yield 'basin_tangent_eval.py','basinTailEval',*extra
                if mode=='diffusion':
                    yield 'basin_tangent_eval.py','basinTailDraw',*extra,'--generate'


def run(dry_run=False):
    def execute(*args):
        cmd = [sys.executable,'-B',*map(str,args)]
        if dry_run:
            print(*cmd)
        else:
            subprocess.run(cmd,cwd=HERE,check=True)
    # A dry run previews the published work list. Actual training always uses
    # newly scored observations, without reading test metrics or saved winners.
    if dry_run:
        scores = rows(HERE/'results/basin_scores.csv')
    for n,d,k in CASES:
        for s in SEEDS:
            execute('basin_scan.py','basinScan',n,d,s,k)
            if dry_run:
                pool = [r for r in scores if (r['name'],int(r['data_seed']),int(r['seed']))==(n,d,s)]
            else:
                pool = rows(HERE/'out/basinScan'/f'{n}_{d}_{s}'/'scores.csv')
            for job in schedule(n,d,s,pool):
                execute(*job)
    execute('basin_trace.py','basinTrace')
    execute('basin_trace.py','basinTailTrace','--tail')
    execute('basin_case.py','basinCase')
    execute('basin_report.py')
    execute('plot_basin.py')


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dry-run',action='store_true')
    run(**vars(p.parse_args()))
