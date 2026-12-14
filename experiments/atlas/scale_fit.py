"""Cross-fit the last decoder residual without changing the learned chart coordinates."""
import hashlib
import math
import torch

import observed_step
import scale_data
import scale_jet
from chart_regression import Regression,install
from chart_tracks import variants
from connected_fit import inputs
from pilot import OUT
from report import table
from scale_policy import calibrate,scaled
from step_eval import arguments


def identity(net,x):
    h = hashlib.sha256()
    for name,t in [('train',x),*net.state_dict().items()]:
        h.update(str((name,tuple(t.shape),t.dtype)).encode())
        h.update(t.detach().cpu().numpy().tobytes())
    return h.hexdigest()


@torch.no_grad()
def run(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    net,_,x,_,_,_ = inputs(cfg)
    raw,steps = observed_step.variants(net,x)
    raw = raw['raw_safe']
    full,folds = scale_data.training(cfg,x)
    radius = (x.double()-x.double().mean(0)).norm().item()/len(x)**.5
    log,scales = calibrate(raw,folds,radius)
    table(dest/'folds.csv',log)
    table(dest/'scales.csv',[dict(tag=t,**r) for t,b in scales.items() for r in b])
    fits,records = variants(raw,x,full,penalty=scale_jet.terms(raw,full),tags=scale_jet.TAGS)
    table(dest/'fit.csv',records)
    # Cache only reproducible residual coefficients, no observations or model copies.
    state = {t:[e.decoder.correction.cpu().state_dict() for e in fits[t].moe.experts]
             for t in scale_jet.TAGS}
    torch.save(dict(digest=identity(net,x),steps=steps,scales=scales,state=state),dest/'fit.pth')


def build(net,x,folder):
    cache = torch.load(OUT/folder/'fit.pth',map_location='cpu',weights_only=True)
    if identity(net,x)!=cache['digest']:
        raise ValueError('Different chart weights or training observations.')
    steps = cache['steps']
    if (len(steps)!=net.moe.n_experts or not steps
            or any(not 0.<=r['alpha']<=1. or not 0.<r['variance']<math.inf
                   or r['variance']!=steps[0]['variance'] for r in steps)):
        raise ValueError('Invalid cached encoder step.')
    raw = observed_step.update(net,x,x.new_tensor(steps[0]['variance']))
    for k,e in enumerate(raw.moe.experts):
        if steps[k]['expert']!=k or float(e.encoder.radius)!=steps[k]['radius']:
            raise ValueError('Changed chart order or observation scale.')
        e.encoder.strength = steps[k]['alpha']
    models = {'base':raw}
    for tag,layers in cache['state'].items():
        maps = [Regression(**{k:v.to(x.device) for k,v in state.items()},degree=1) for state in layers]
        models[tag] = install(raw,maps,x.size(1))
    for key in ('shared','least','screen'):
        models[key] = scaled(models['noise_cov'],cache['scales']['noise_cov'],key)
    models['screen_c1'] = scaled(models['tangent'],cache['scales']['tangent'],'screen')
    return models


if __name__=='__main__':
    run(arguments())
