"""Split only the residual fit. The pretrained chart model stays fixed."""
import torch

import chart_tracks as tracks


def _ks(cfg):
    stats = tracks.checkpoint(cfg.source/'log/ks/x64_z64/seed1/normalization.pth')
    data = tracks.pde.load_data('ks')
    if data['dt']!=.05 or data['split_ranges']['train']!=(0,3939):
        raise ValueError('Unexpected KS integration grid.')

    def normalize(x):
        return (x-stats['center'])/stats['scale']

    return data,normalize


def extra_ks(cfg):
    """Complete runs crossing the validation/test cut, omitted from both splits."""
    data,normalize = _ks(cfg)
    cut = data['split_ranges']['test'][0]
    if cut!=5252 or data['split_ranges']['val']!=(3939,cut):
        raise ValueError('Unexpected KS validation interval.')
    # bursts requires start >= lower and start + 30 < upper.
    windows = tracks.bursts(tracks.pde.RAW,(cut-30,cut+30),data['dt'])
    held = normalize(windows)
    if held.shape!=(10,21,64) or not torch.isfinite(held).all():
        raise ValueError('Incomplete KS transition windows.')
    return held.to(cfg.device)


def training(cfg,x,*,tracks_only=False):
    """Return the original archive, then fit on the first and second halves in turn."""
    if cfg.name=='ks':
        data,normalize = _ks(cfg)
        main = normalize(data['train'])
        runs = normalize(tracks.bursts(tracks.pde.RAW,data['split_ranges']['train'],data['dt']))
        if main.shape!=(1,3939,64) or runs.shape!=(1303,21,64) or x.shape!=(4096,64):
            raise ValueError('Unexpected KS training batch.')
        cut = main.size(1)//2
        start = 3*torch.arange(len(runs))
        full = [main,runs]
        # A 21-frame saved run uses a 30-step integration interval. Retain
        # the ten runs straddling the midpoint only in the full archive.
        left = [main[:,:cut],runs[start+30<cut]]
        right = [main[:,cut:],runs[start>=cut]]
    elif cfg.name=='lorenz':
        train = tracks.generate_training_data()['train']
        if train.shape!=(16,2000,64) or x.shape!=(5000,64):
            raise ValueError('Unexpected Lorenz training batch.')
        full,left,right = [train],[train[:8]],[train[8:]]
    else:
        raise ValueError('Expected ks or lorenz.')
    if not all(torch.isfinite(v).all() for v in [x,*full]):
        raise ValueError('Nonfinite training observation.')
    archive = tracks.archive(x,full)
    if tracks_only:
        return full
    # Compare whole observations, never a single coordinate or a rounded distance.
    blocks = [x.cpu()]+[torch.cat([v.flatten(0,1) for v in side]) for side in (left,right)]
    _,ids = torch.unique(torch.cat(blocks),dim=0,return_inverse=True)
    original,a,b = ids.split([len(v) for v in blocks])
    if torch.isin(a,b).any():
        raise ValueError('Fit and held observations overlap.')
    folds = []
    for fit,held,index in ((left,right,a),(right,left,b)):
        subset = x[torch.isin(original,index).to(x.device)]
        if not len(subset):
            raise ValueError('Empty fitting fold.')
        folds.append((subset,tracks.archive(subset,fit),[v.to(x) for v in held]))
    return archive,folds
