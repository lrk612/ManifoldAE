"""Order-preserving pairing of visible Lorenz switches on two trajectories."""
from math import isfinite


def _paths(events):
    groups = {}
    last = None
    for i,row in enumerate(events):
        path,frame = row['path'],row['frame']
        if not isfinite(frame) or (last is not None and (path,frame)<last):
            raise ValueError('Expected finite frames ordered by path and time')
        last = path,frame
        groups.setdefault(path,[]).append((i,frame,row['src'],row['dst']))
    return groups


def _align(a,b,limit):
    # Align a whole path, not separate expert pairs: crossings are forbidden.
    # Score each suffix by (number matched, minus total absolute frame offset).
    n,m = len(a),len(b)
    moves = [bytearray(m) for _ in range(n)]
    below = [(0,0.)]*(m+1)
    for i in range(n-1,-1,-1):
        _,time,src,dst = a[i]
        current = [(0,0.)]*(m+1)
        for j in range(m-1,-1,-1):
            _,other,u,v = b[j]
            # Prefer a direct match on ties, then keep the earlier clean event.
            if current[j+1]>=below[j]:
                current[j],moves[i][j] = current[j+1],1
            else:
                current[j] = below[j]
            if src==u and dst==v and abs(time-other)<=limit:
                count,cost = below[j+1]
                candidate = count+1,cost-abs(time-other)
                if candidate>=current[j]:
                    current[j],moves[i][j] = candidate,2
        below = current
    i = j = 0
    while i<n and j<m:
        step = moves[i][j]
        if step==2:
            yield a[i][0],b[j][0]
        if step!=1:
            i += 1
        if step!=0:
            j += 1


def match(clean,shifted,limit=1.):
    """Return original index pairs, maximizing count before minimizing time drift."""
    if not isfinite(limit) or limit<0:
        raise ValueError('Expected a finite nonnegative frame tolerance')
    left,right = _paths(clean),_paths(shifted)
    return [pair for path,a in left.items() if path in right
            for pair in _align(a,right[path],limit)]
