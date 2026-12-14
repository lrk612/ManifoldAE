"""Use an absolute, dimensionless lower limit on the geometric conflict."""
import argparse
import torch

from coverage_probe import checkpoint
from pilot import OUT
from report import table
from separator_rank import ranks
from step_eval import arguments


def select(risk,group,threshold=.5):
    if risk.ndim!=1 or risk.shape!=group.shape or not torch.isfinite(risk).all():
        raise ValueError('Invalid score grid.')
    _,inv,count = group.unique(return_inverse=True,return_counts=True)
    conflict = risk>=threshold
    number = torch.bincount(inv[conflict],minlength=len(count))
    quota = torch.minimum(count//2,number)
    if not quota.sum():
        raise ValueError('No comparable conflicts.')
    rnd = torch.rand(len(inv),generator=torch.Generator().manual_seed(328)).to(risk.device)
    def pick(value):
        keep = ranks(value,group)<quota[inv].double()/count[inv]
        ids = torch.where(keep)[0]
        if len(ids)!=int(quota.sum()):
            raise ArithmeticError('Mismatched quotas.')
        return ids[group[ids].argsort(stable=True)]
    high,random,low = pick(-risk),pick(rnd),pick(risk)
    if not conflict[high].all() or torch.isin(high,low).any():
        raise ArithmeticError('Invalid absolute rank comparison.')
    return dict(high=high,random=random,low=low)


def filter_bank(cfg):
    dest = OUT/cfg.tag
    dest.mkdir(parents=True,exist_ok=False)
    raw = checkpoint(OUT/cfg.source_bank/'selected.pth')
    if raw['start']!=cfg.start or raw['name']!=cfg.name:
        raise ValueError('Wrong candidate file.')
    bank = raw['bank']
    bank.update(select(bank['risk'],bank['group']))
    rows = []
    for subset in ('high','random','low'):
        ix = bank[subset]
        stats = {k:float(bank[k][ix].median()) for k in ('risk','q','length','err','gap','speed')}
        rows.append(dict(arm=subset,n=len(ix),total=len(bank['k']),
                         conflict=int((bank['risk']>=.5).sum()),common=int(torch.isin(ix,bank['high']).sum()),
                         above=int((bank['risk'][ix]>=.5).sum()),ready=int((bank['err'][ix]<=.05).sum()),**stats))
        print(rows[-1],flush=True)
    torch.save(raw,dest/'selected.pth')
    table(dest/'choices.csv',rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source-bank',required=True)
    filter_bank(arguments(parser=p))
