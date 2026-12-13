"""Assemble fixed-domain inverse checks and the open-path experiments."""
import argparse
import math
from pathlib import Path

from chord_report import summary
from report import HERE,rows,table


def method(tag):
    key,i,branch = tag.split('/')
    if key=='encodeI':
        return branch
    if key=='afterI':
        return 'foot_derivative'
    if key=='preserveI':
        return 'preserve_'+branch
    return {'combinedG':'original','footH':'foot','stationaryI':'stationary',
            'tubeI':'tube','foot_tubeI':'foot_tube'}[key]


def diagnostic(steps,angles):
    for tag,split in dict.fromkeys((r['tag'],r['split']) for r in steps):
        def matching(data):
            return [v for v in data if v['tag']==tag and v['split']==split]
        s = matching(steps)
        a = matching(angles)
        n = sum(int(v['owned']) for v in s)
        row = dict(name=s[0]['name'],K=s[0]['K'],variant=method(tag),tag=tag,split=split,n=n)
        for key in ('direct','corrected','tangent'):
            row[key+'_rms'] = math.sqrt(sum(float(v[key+'_sq']) for v in s)/n)
        for mode in ('direct','corrected'):
            for k in ('errors','train_bad','test_bad','cross_bad','train_flat','test_flat','cross_flat'):
                key = mode+'_'+k
                row[key] = sum(int(v[key]) for v in s)
        for key in ('bad','flat','near','scaled_near','both_near','separated','angle_needed','reversed'):
            row[key] = sum(int(v[key]) for v in a)
        if row['bad']!=row['direct_test_bad']+row['direct_cross_bad']:
            raise ValueError('Direction counts do not match secant audit.')
        yield row


def collect(root,output):
    def read(pattern):
        return [v for p in sorted(root.glob(pattern)) for v in rows(p)]
    # Reuse the paired controls. Generation is performed once per model.
    base = [r for r in rows(HERE/'results/chords.csv') if r['variant'] in ('original','foot')]
    scores = {r['tag']:r for r in base}
    for name in ('auditI','encTestI','afterTestI','safeTestI'):
        scores.update({r['tag']:r for r in read(name+'/*/samples.csv')})
    results = {(r['tag'],r['split']):r for r in base}
    for name in ('auditI','newI','encTestI','encBurstI','afterTestI','afterBurstI',
                 'safeTestI','safeBurstI'):
        for p in sorted(root.glob(name+'/*/tests.csv')):
            for r in summary(p.parent,scores,identify=method):
                key = r['tag'],r['split']
                if key in results:
                    for field in ('train_bad','test_bad','cross_bad','actual_bad','both'):
                        assert int(results[key][field])==int(r[field])
                results[key] = r
    updates = []
    for name in ('encodeI','afterI','preserveI'):
        for p in sorted(root.glob(name+'/*/fit.csv')):
            for r in rows(p):
                tag = f"{name}/{p.parent.name}/{r['mode']}"
                if tag in scores:
                    r['noise_change'] = r.pop('noise_change','')
                    updates.append(dict(tag=tag,variant=method(tag),**r))
    angles = read('diagI/*/angles.csv')
    measures = list(diagnostic(read('diagI/*/steps.csv'),angles))
    for r in measures:
        check = results[r['tag'],r['split']]
        for k in ('train_bad','test_bad','cross_bad'):
            assert r['direct_'+k]==int(check[k])
        assert abs(r['direct_rms']-float(check['hard']))<1.e-5
    trials = []
    for group in ('matched','path','both'):
        for r in rows(root/'chainI'/group/'scores.csv'):
            r['seed'] = r.pop('seed','1')
            trials.append(r)
    trials.extend(read('pairI/*/scores.csv'))
    table(output/'inverse_fit.csv',list(results.values()))
    table(output/'derivative_transfer.csv',read('transferI/*/transfer.csv'))
    table(output/'inverse_layers.csv',updates)
    table(output/'stationarity.csv',measures)
    table(output/'secant_origin.csv',angles)
    table(output/'path_screen.csv',read('pathI/*.csv'))
    table(output/'path_fit.csv',trials)
    table(output/'path_extension.csv',rows(root/'pairI/expand1/extension.csv'))


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=HERE/'out')
    collect(p.parse_args().root,HERE/'results')
