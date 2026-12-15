"""Compare two gates on the same frozen experts and separate trajectories."""
import math

import torch


def _pick(values,labels):
    return values.gather(-1,labels.unsqueeze(-1)).squeeze(-1)


def _ends(mask):
    return mask[:,:-1] | mask[:,1:]


def _pair(mask,labels):
    """Both experts must satisfy the condition on both frames of an edge."""
    common = mask[:,:-1] & mask[:,1:]
    return _pick(common,labels[:,:-1]) & _pick(common,labels[:,1:])


def _aba(labels):
    return ((labels[:,:-2]==labels[:,2:]) & (labels[:,1:-1]!=labels[:,:-2])).sum()


@torch.no_grad()
def audit(before,after,error,tolerance=.05):
    """All inputs are [track,time,expert]. Logits are raw and errors normalized.

    Counts use frames, original switches (edges), or actual new switches
    (switches). Edge identity is track and time, regardless of expert labels.
    owner counts original edges with either original owner above tolerance.
    fixed_* uses the same edges even if the new gate no longer switches there.
    both_ok checks all four errors, inside checks both candidates at both ends.
    aba counts A-B-A windows, not individual switches.

    Offline upper bounds only. Of failed frames, second/candidate/any_ok count
    successful substitutes at rank two, within 0.5 logits, or anywhere.
    Of owner failures, e2/support/all require a substitute on every failed end.
    common and orig_pair require one expert to cover both ends, either among
    all experts or among the two original owners. distinct counts failed frames
    touching original switches once, with point_second/point_any on that subset.
    """
    if before.ndim!=3 or before.shape!=after.shape or before.shape!=error.shape or not before.numel():
        raise ValueError('Expected matching nonempty [track,time,expert] tensors')
    if not math.isfinite(tolerance) or tolerance<0 or (error<0).any():
        raise ValueError('Invalid error or tolerance')
    if not all(torch.isfinite(t).all() for t in (before,after,error)):
        raise ValueError('Nonfinite input')

    valid = error<=tolerance
    a,b = before.argmax(-1),after.argmax(-1)
    fail,bad = ~_pick(valid,a),~_pick(valid,b)
    old = a[:,:-1]!=a[:,1:]
    new = b[:,:-1]!=b[:,1:]
    added = new & ~old
    owner = old & _ends(fail)
    failed_now = _ends(bad)
    current = after>=after.amax(-1,keepdim=True)-.5
    both = _pair(valid,b)
    inside = _pair(current,b)

    # Exclude the original winner even at ties. argmax breaks ties by index.
    if before.size(-1)>1:
        runner = before.scatter(-1,a.unsqueeze(-1),-torch.inf).argmax(-1)
        second = _pick(valid,runner)
    else:
        second = torch.zeros_like(fail)
    candidate = (valid & (before>=before.amax(-1,keepdim=True)-.5)).any(-1)
    any_ok = valid.any(-1)
    same = valid[:,:-1] & valid[:,1:]
    original = _pick(same,a[:,:-1]) | _pick(same,a[:,1:])
    touching = torch.zeros_like(fail)
    touching[:,:-1] |= old
    touching[:,1:] |= old
    point = touching & fail

    def attainable(ok):
        return (owner & ~_ends(fail & ~ok)).sum()

    counts = dict(
        frames=fail.numel(),failed=fail.sum(),new_failed=bad.sum(),changed=(a!=b).sum(),
        rescued=(fail & ~bad).sum(),damaged=(~fail & bad).sum(),
        edges=old.sum(),owner=owner.sum(),old_both_ok=(old & _pair(valid,a)).sum(),
        fixed_owner=(old & failed_now).sum(),fixed_rescued=(owner & ~failed_now).sum(),
        fixed_damaged=(old & ~owner & failed_now).sum(),
        switches=new.sum(),kept=(new & old).sum(),dropped=(old & ~new).sum(),added=added.sum(),
        added_owner=(added & failed_now).sum(),added_both_ok=(added & both).sum(),
        failed_owner=(new & failed_now).sum(),both_ok=(new & both).sum(),
        inside=(new & inside).sum(),inside_ok=(new & inside & both).sum(),
        old_aba=_aba(a),aba=_aba(b),
        second=(fail & second).sum(),candidate=(fail & candidate).sum(),any_ok=(fail & any_ok).sum(),
        e2=attainable(second),support=attainable(candidate),all=attainable(any_ok),
        common=(owner & same.any(-1)).sum(),orig_pair=(owner & original).sum(),
        distinct=point.sum(),point_second=(point & second).sum(),point_any=(point & any_ok).sum())
    return {k:int(v) for k,v in counts.items()}
