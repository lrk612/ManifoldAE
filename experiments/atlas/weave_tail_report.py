"""Verify replay of high-separation physical pairs and every failed frame."""
from report import rows
from slope_gate_report import MODEL,check
from slope_pair_report import key,unique


SITE = ('stem','expert','first','second')


def collect(src,data):
    output = dict(tail=[],alternatives=[],failures=[])
    examples = unique([r for r in data['physical'] if int(r['success']) and
                       float(r['restart_distance'])>.05],SITE)
    native = {r['stem']:r for r in data['contact'] if r['policy']=='wide'}
    fine = {r['stem']:r for r in data['flow'] if r['policy']=='wide' and r['grid']=='16'}
    check(len(native)==len(fine)==18 and set(native)==set(fine),'held-out samples')
    for stem,b in native.items():
        folder = src/'weaveTail'/stem
        group = rows(folder/'summary.csv')
        failures = rows(folder/'failures.csv') if (folder/'failures.csv').exists() else []
        alternatives = rows(folder/'cases.csv') if (folder/'cases.csv').exists() else []
        check(all(key(r,MODEL)==key(b,MODEL) for r in group+failures+alternatives),stem)
        summary = unique(group,('grid',))
        check(set(summary)=={('1',),('16',)},stem)
        unique(failures,('grid','path','frame'))
        for grid,ref in [('1',b),('16',fine[stem])]:
            s = summary[grid,]
            selected = [r for r in failures if r['grid']==grid]
            check(key(s,('n','bad','unavailable','test_seed'))==key(ref,('n','bad','unavailable','test_seed'))
                  and int(s['checked'])==len(selected)==int(s['bad'])
                  and sum(int(v['available'])==0 for v in selected)==int(s['unavailable'])
                  and sum(float(v['rank'])>=.95 for v in selected)==int(s['beyond95']),stem)
        for r in failures:
            best,actual = float(r['best']),float(r['selected'])
            check(r['grid'] in ('1','16') and r['test_seed']==summary[r['grid'],]['test_seed']
                  and 0<=best<=actual and actual>.05 and (best>.05)==(int(r['available'])==0)
                  and 0<=float(r['rank'])<=1 and 0<=int(r['path'])<10 and 0<=float(r['frame'])<=1999,stem)
        for r in alternatives:
            original = examples.pop(key(r,SITE))
            check(r['distance']==original['restart_distance'] and r['i']!=r['j'] and
                  r['original']==original['wide_A'] and r['shared']==original['wide_U'] and
                  (float(r['best'])<=.05)==(int(r['choices'])>0) and
                  (float(r['best'])<=.025)==(int(r['accurate_choices'])>0),stem)
            a = float(r['alpha'])
            if r['need']:
                check((float(r['need'])>a)==bool(int(r['shared'])),stem)
            check(all(0<=float(r['rank_'+side])<=1 for side in ('a','b')),stem)
        output['tail'].extend(group)
        output['alternatives'].extend(alternatives)
        output['failures'].extend(failures)
    check(not examples,'unaccounted physical roots')
    return output
