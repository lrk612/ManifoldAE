"""Small CSV fixtures for auditing old, newly active and transferred intersections."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    from receiver_report import TAGS,root_counts


def row(tag,expert=0,**changes):
    # Two source crossings, only one of which has a usable alternative.
    r = dict(split='test',tag=tag,expert=expert,sites=2,n=2,top=2,inside=2,owned=2,
             removed=0,added=0,top_added=0,top_removed=0,both=0,inaccurate=0,
             live_never=1,never=1,learned=0,lost=0,resolved=0)
    r.update(changes)
    for b in (2,4,8,16):
        r.setdefault(f'locked_{b}',0)
        r.setdefault(f'unfit_{b}',r['never'])
    return {k:str(v) for k,v in r.items()}


class ReceiverReportTests(unittest.TestCase):
    def test_empty_audit_and_missing_nonempty_chart(self):
        sites = {('train','0'):dict(roots='2',inside='0',owned='0'),('test','0'):dict(roots='0')}
        out = list(root_counts([],sites))
        fields = set(row('base'))-{'split','tag','expert','sites'}
        self.assertEqual(len(out),2*len(TAGS))
        for r in out:
            self.assertEqual({f:r[f] for f in fields},dict.fromkeys(fields,0))
        sites['train','0']['inside'] = '1'
        with self.assertRaises(ValueError):
            list(root_counts([],sites))

    def test_omitted_base_with_new_activity(self):
        sites = {('test','0'):dict(roots='2')}
        new = row('control',n=0,top=0,inside=1,owned=1,added=1,top_added=1,never=0)
        out = {r['tag']:r for r in root_counts([new],sites)}
        self.assertEqual(set(out),set(TAGS))
        self.assertEqual(out['base']['inside'],0)
        r = out['control']
        self.assertEqual((r['n'],r['never'],r['added'],r['live_never'],r['owned']),(0,0,1,1,1))

    def test_learning_an_inverse_does_not_imply_a_successful_transfer(self):
        sites = {('test','0'):dict(roots='2')}
        # Both leave the source. Only the one with a pre-existing receiver succeeds.
        changed = row('frame',inside=0,owned=0,removed=2,top_removed=2,both=1,
                      learned=1,never=0,live_never=0)
        data = [row(t) for t in TAGS if t!='frame']+[changed]
        r = next(r for r in root_counts(data,sites) if r['tag']=='frame')
        self.assertEqual((r['learned'],r['removed'],r['both'],r['resolved']),(1,2,1,0))
        missing = {f'unfit_{b}':'1' for b in (2,4,8,16)}
        for bad in (dict(resolved='1',both='0'),dict(resolved='1',learned='0',never='1',**missing)):
            with self.subTest(bad=bad),self.assertRaises(ValueError):
                list(root_counts(data[:-1]+[dict(changed,**bad)],sites))

    def test_paired_controls_cannot_cancel_across_experts(self):
        sites = {('test',str(k)):dict(roots='2') for k in range(2)}
        for kind in ('gate','map'):
            data = []
            for k in range(2):
                for t in TAGS:
                    change = {}
                    if kind=='gate' and t==('wide','fixed')[k]:
                        change = dict(inside=1,owned=1,removed=1,top_removed=1)
                    if kind=='map' and (t=='wide')==bool(k):
                        change = {f'unfit_{b}':2 for b in (2,4,8,16)}
                    data.append(row(t,k,**change))
            with self.subTest(kind=kind),self.assertRaises(ValueError):
                list(root_counts(data,sites))


if __name__=='__main__':
    unittest.main()
