"""Echo task selection uses previous training alone and never overwrites raw data."""
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import basin_report
    import echo_run as driver


class TestEchoRun(unittest.TestCase):
    def test_transfer_plan(self):
        groups = ['echoField','echoBasis','echoSeries','echoLo','echoSelective','echoCoverage']
        jobs = list(driver.schedule(Path('unused'),groups,True,Path('archive')))
        self.assertEqual(Counter(j[1] for j in jobs),dict(echoField=4,echoBasis=24,echoSeries=11,
                                                         echoLo=1,echoSelective=20,echoCoverage=4))
        self.assertEqual(len(jobs),len(set(driver.target(Path('out'),j) for j in jobs)))
        self.assertEqual(sum(j[2]=='fhn_stable' for j in jobs),8)
        self.assertNotIn('fhn',{j[2] for j in jobs})
        with self.assertRaises(ValueError):
            list(driver.schedule(Path('unused'),['echoSeries'],True))

    def test_preview(self):
        jobs = list(driver.schedule(Path('unused'),['echoHead','echoProbe','echoFine'],True))
        self.assertEqual(Counter(j[1] for j in jobs),dict(echoProbe=84,echoHead=49,echoFine=7))
        self.assertEqual(len({driver.target(Path('out'),job) for job in jobs}),len(jobs))
        self.assertEqual(sum(j[1]=='echoHead' and j[2:6]==('klein',1,11,'diffusion') for j in jobs),2)
        with patch.object(driver.subprocess,'run') as run,redirect_stdout(StringIO()) as output:
            driver.run(['echoCase'],dry_run=True,report=True)
            run.assert_not_called()
            self.assertEqual(len(output.getvalue().splitlines()),3)

    def test_refinement_boundary_and_changed_only(self):
        def read(tag,_):
            return [dict(arm='ring',changed='0',before=threshold)] if tag=='echoHead' else [dict(changed='2')]
        args = ('klein',1,11,'diffusion',7)
        threshold = '.25'
        self.assertFalse(list(driver.followup('echoDense',args,read)))
        threshold = '.249'
        self.assertTrue(list(driver.followup('echoDense',args,read)))
        self.assertFalse(list(driver.followup('echoFirstEval',args,read)))
        gen, = driver.followup('echoSecondGen',args,read)
        self.assertEqual(gen[-3:],('--root','echoDense','--generate'))

    def test_actual_schedule_uses_raw_training(self):
        # One diffusion model changed, its reconstruction control stayed fixed.
        def read(path):
            if path.name=='scores.csv':
                return [dict(valid=1,trial=0,stress=1,local=1,diffusion=1,clean=1)]
            self.assertEqual(path.parent.parent.name,'echoHead')
            mode = path.parent.name.split('_')[3]
            return [dict(name='lorenz',data_seed='1',seed='11',mode=mode,trial='0',arm=a,
                         changed=int(mode=='diffusion')) for a in ('ring','center')]
        with patch.object(driver,'rows',read),patch.object(basin_report,'SEEDS',[11]), \
                patch.object(basin_report,'CASES',[('lorenz',1,8)]):
            jobs = list(driver.schedule(Path('out'),['echoThirdEval','echoThirdGen']))
        self.assertEqual([j[1] for j in jobs],['echoThirdEval','echoThirdGen'])
        self.assertTrue(all(j[5]=='diffusion' for j in jobs))

    def test_fail_fast_and_existing_outputs(self):
        with TemporaryDirectory() as tmp,patch.object(driver,'HERE',Path(tmp)), \
                patch.object(driver.subprocess,'run') as run,redirect_stdout(StringIO()):
            run.side_effect = subprocess.CalledProcessError(1,['first'])
            with self.assertRaises(subprocess.CalledProcessError):
                driver.run(['echoCase','echoNoise'],report=True)
            self.assertEqual(run.call_count,1)
            self.assertTrue(run.call_args.kwargs['check'])
            existing = Path(tmp)/'out/echoCase/case.csv'
            existing.parent.mkdir(parents=True)
            existing.write_text('existing')
            with self.assertRaises(FileExistsError):
                driver.run(['echoCase'])
            self.assertEqual(run.call_count,1)
            self.assertEqual(existing.read_text(),'existing')
