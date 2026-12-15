"""Independent collision witnesses when score policies share all coordinate heads."""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ATLAS = Path(__file__).resolve().parents[1]/'experiments/atlas'
with patch.object(sys,'path',[str(ATLAS),*sys.path]):
    import flow_witness
    import slope_pairs
    import weave_contacts as audit
    import weave_fit as fit


class Projection:
    def encoder(self,h):
        return h[:,:2]

    def decoder(self,z):
        return torch.nn.functional.pad(z,(0,62))

    def __call__(self,h):
        z = self.encoder(h)
        return self.decoder(z),z


def crossing():
    # The two observed lines miss each other by 0.16 but intersect in both charts.
    x = torch.zeros(2,2,64,dtype=torch.double)
    x[0,:,0] = x[1,:,1] = torch.tensor([-1.,1.])
    x[1,:,2] = .16
    tracks = SimpleNamespace(original=x,projection=torch.eye(3,64,dtype=x.dtype),
                             mean=np.zeros(3),sd=np.ones(3))
    moe = SimpleNamespace(experts=[Projection(),Projection()],
                          gate=lambda h:h.new_tensor([0.,-.1]).expand(len(h),-1))
    moe.expert_outputs = lambda h:(torch.stack([e(h)[0] for e in moe.experts],1),moe.gate(h).softmax(1))
    net = SimpleNamespace(moe=moe,autoencoder=SimpleNamespace(encode=lambda y,t:y/.99,decode=lambda y:y))
    return net,tracks


class TestWeaveContacts(unittest.TestCase):
    def test_real_solver_with_two_synthetic_lines(self):
        net,tracks = crossing()
        def segment(split,i,local):
            self.assertEqual(split,451198)
            self.assertIn(i,(0,2))
            return lambda s:np.array([0.,2*s-1,.16] if i else [2*s-1,0.,0.])
        def rhs(t,u):
            side = u[2]>.08
            return np.array([200.*~side,200.*side,np.zeros_like(u[2])])
        with patch.object(slope_pairs,'segment',segment),patch.object(flow_witness,'rhs',rhs):
            result = audit.evaluate(net,tracks,1.,torch.tensor([0,1]))
        r, = result['summary']
        self.assertEqual((r['segments'],r['pairs'],r['chords'],r['roots']),(4,2,2,2))
        self.assertEqual((r['ode_checked'],r['ode_confirmed'],r['ode_top']),(2,2,1))
        self.assertEqual((r['ode_top_forced'],r['ode_confirmed_over10']),(1,2))
        self.assertAlmostEqual(r['ode_top_max'],.16)
        self.assertEqual(sum(v['worst_confirmed_top'] for v in result['contacts']),1)
        self.assertEqual(result['seams'],[])

    def test_refinement_can_change_owner_or_fail(self):
        def case(approx,actual,d):
            r = dict(expert=1,both_top=approx,confirmed=1,confirmed_top=actual)
            for name in ('dense','restart'):
                for k,v in dict(valid=1,u=.25,v=.75,distance=d,decoded=1.e-9,owner_a=1,owner_b=actual).items():
                    r[name+'_'+k] = v
            return r
        cases = [case(0,1,.1000000001),case(1,0,.12),
                 dict(case(1,1,.2),restart_v=.76,confirmed=0,confirmed_top=0)]
        r = audit.confirmed(cases,17)
        self.assertEqual((r['ode_unchecked'],r['ode_promoted'],r['ode_demoted']),(14,1,1))
        self.assertEqual((r['ode_top_over10'],r['ode_top_forced'],r['ode_confirmed_forced']),(1,0,1))
        self.assertEqual((r['ode_confirmed_max'],r['ode_top_max']),(.12,.1000000001))
        self.assertIsNone(audit.confirmed([],0)['ode_top_max'])
        cases[-1]['confirmed_top'] = 1
        with self.assertRaises(ValueError):
            audit.confirmed(cases,17)

    def test_shared_prior_and_cli_tables(self):
        net,tracks = crossing()
        prior = net.moe.gate
        x = tracks.original
        params = {p:x.new_tensor([1.,i,1.]) for i,p in enumerate(fit.POLICIES)}
        model = SimpleNamespace(high=x.flatten(0,1)),net,x.new_zeros(64,64),x.new_tensor(1.),1.,params
        args = 'weaveContact','lorenz',1,11,'diffusion',2
        def scan(net,tracks,radius,parent):
            self.assertIs(net.moe.gate.prior,prior)
            self.assertEqual(parent.tolist(),[0,1])
            return dict(summary=[dict(top=3,ode_top=1,ode_top_max=.03)],contacts=[dict(expert=0)],seams=[])
        with patch.object(fit,'prepare',return_value=model),patch.object(audit,'observations',return_value=tracks), \
                patch.object(audit,'evaluate',side_effect=scan) as evaluate,patch.object(audit,'table') as save, \
                patch.object(Path,'mkdir'),patch.object(Path,'exists',return_value=False):
            audit.run(*args)
            self.assertIs(net.moe.gate,prior)
            self.assertEqual(evaluate.call_count,len(fit.POLICIES))
            self.assertEqual([a.args[0].name for a in save.call_args_list],['summary.csv','contacts.csv'])
            for call in save.call_args_list:
                group = call.args[1]
                self.assertEqual([r['policy'] for r in group],list(fit.POLICIES))
                self.assertEqual({r['test_seed'] for r in group},{451198})
                self.assertTrue(all(r['theta']==audit.digest(params[r['policy']]) for r in group))
            evaluate.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                audit.run(*args)
            self.assertIs(net.moe.gate,prior)
