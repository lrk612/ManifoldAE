"""Continuous tangent-rank checks for trained Softplus chart maps.

In a frame [B,N] at the center of each patch, bound tangent and normal
displacements separately. Carry an affine enclosure through every layer and back-propagate derivative errors through the nominal slopes.

These are float64 numerical bounds, without directed rounding. Monotonicity
and rank refer to mathematical Softplus. The bounds also enclose values and
one-sided slopes of PyTorch's thresholded implementation, which is not C1.
"""
import argparse
import time

import numpy as np
from scipy.special import expit
import torch
from pilot import load
from noise import Corrected
from topology import ManifoldDataset, _surface


def _affine(layer, prev=None):
    if prev is None:
        return layer.weight.T.numpy().copy(), layer.bias.numpy()
    return ((layer.weight @ prev.weight).T.numpy().copy(),
            layer(prev.bias).numpy())


def clean_base(net):
    # At fixed t=.99 the time correction and its spatial derivative vanish.
    base = net.autoencoder
    return base.backbone if isinstance(base,Corrected) else base


@torch.no_grad()
def layers(net, name):
    """Fold affine pairs, observation projection, and fixed time embedding."""
    pr = ManifoldDataset(name, high_dim=64, seed=getattr(net,'data_seed',1)).projection_matrix.astype(float)
    base = clean_base(net)
    e = base.encoder
    t = base.time_embed(torch.tensor([[.99]], dtype=torch.double)).numpy()[0]
    a, b = _affine(e[0])
    common = [(.99*pr.T @ a[:64], b+t @ a[64:], e[1]), (*_affine(e[2]), e[3])]
    g = net.moe.gate
    q = g.query_net
    rhs = g.expert_embeddings.T.numpy()*g.scale
    w, c = _affine(q[2])
    gate = [(*_affine(q[0], e[4]), q[1]), (w@rhs, c@rhs)]
    experts = []
    for expert in net.moe.experts:
        m = expert.encoder
        experts.append([(*_affine(m[0], e[4]), m[1]), _affine(m[2])])
    return common, gate, experts


def norm(x, axis=1):
    return np.sqrt((x*x).sum(axis))


def surface(name, cells, h):
    """Frames, displacement radii, and a principal-angle bound on a rectangle.

    u has half-width h. For the strip v has half-width h/(2*pi).
    The linear Taylor term of x is tangent. ||x-x_center|| <= t follows
    from orthogonal coordinate directions along the straight parameter path.
    The normal component is bounded by the second-order remainder n.
    """
    u, v = cells.T
    c, s, a, b = np.cos(u), np.sin(u), np.cos(v), np.sin(v)
    z = np.zeros_like(u)
    one = np.ones_like(u)
    if name == 'torus':
        x = _surface(name, u, v)
        e = np.stack((-s, c, z), 1)
        f = np.stack((-b*c, -b*s, a), 1)
        Q = np.stack((e, f, np.cross(e, f)), 1)
        # Normal is a sphere point at angles (u, v). The normal displacement
        # is bounded directly by 1.5*(1-cos h)+.5*(1-cos h).
        t = np.sqrt((1+.5*a+.5*h)**2+.25)*h
        n, w = h*h, np.sqrt(2)*h
    elif name == 'mobius':
        v = v/(2*np.pi)
        x = _surface(name, u, v)
        a, b = np.cos(u/2), np.sin(u/2)
        radial = np.stack((c, z, s), 1)
        az = np.stack((-s, z, c), 1)
        axis = np.stack((z, one, z), 1)
        f = a[:, None]*radial + b[:, None]*axis
        g = -b[:, None]*radial + a[:, None]*axis
        e = (1+v*a)[:, None]*az + (.5*v)[:, None]*g
        e /= norm(e)[:, None]
        Q = np.stack((e, f, np.cross(e, f)), 1)
        # R=1+v*cos(u/2), ||x_uu||<=R+1.25|v|, ||x_uv||<=sqrt(1.25).
        ratio = 1/(2*np.pi)
        r = 1+v*a
        sup, inf = r+(.25+ratio)*h, np.maximum(.5, r-(.25+ratio)*h)
        vabs = abs(v)+ratio*h
        t = np.sqrt(sup**2+.25*vabs**2+ratio**2)*h
        uu, uv = sup+1.25*vabs, np.sqrt(1.25)
        n = .5*(uu+2*ratio*uv)*h*h
        # Differentiate the two normalized tangent vectors.
        w = np.hypot((uu+ratio*uv)/inf, uv)*h
    else:
        x = _surface(name, u, v)
        d, y = np.cos(u/2), np.sin(u/2)
        p = np.stack((c, s, z, z), 1)
        dp = np.stack((-s, c, z, z), 1)
        q = np.stack((z, z, d, y), 1)
        dq = np.stack((z, z, -y, d), 1)
        length = np.hypot(2+a, .5*b)
        e = ((2+a)[:, None]*dp + (.5*b)[:, None]*dq)/length[:, None]
        f = -b[:, None]*p + a[:, None]*q
        normal = a[:, None]*p + b[:, None]*q
        other = ((2+a)[:, None]*dq - (.5*b)[:, None]*dp)/length[:, None]
        Q = np.stack((e, f, normal, other), 1)
        # ||x_uu||<=1, ||x_uv||<=1/3, ||x_vv||=1/3.
        # ||e_v||=|1+2*cos v|/(2*length²)<=.5. Other unit frame
        # partials have norm <=1. Bound the change in Frobenius norm.
        t = np.hypot(length+h, 1)*h/3
        n, w = h*h, 2.5*h
    # Procrustes alignment of the local frame: normal motion <= sin(theta)
    # and in-plane motion <= 1-cos(theta) <= sin(theta)^2.
    bounds = np.stack(np.broadcast_arrays(t, n, w, w*w), 1)
    if np.any(bounds[:, 2] >= 1):
        raise ValueError('Initial subdivision is too coarse, increase --start')
    return x, Q, bounds


def frame(name, cells, half):
    if name not in ('circle', 'sphere'):
        return surface(name, cells, half)
    if name == 'circle':
        u = cells[:, 0]
        x = np.stack((np.cos(u), np.sin(u)), 1)
        t = np.stack((-x[:, 1], x[:, 0]), 1)
        r = np.full(len(x), half)
        return x, np.stack((t, x), 1), np.stack((r, .5*r*r, r, .5*r*r), 1)
    # Six cube faces mapped radially to the sphere. Derivative norm is 1/|p|.
    a, u, v = cells.T
    p = np.stack((np.ones_like(u), u, v), 1)
    p = np.take_along_axis(p, (np.arange(3)-a.astype(int)[:, None]) % 3, axis=1)
    p *= np.where(a < 3, 1., -1.)[:, None]
    x = p/norm(p)[:, None]
    ref = np.eye(3)[np.abs(x).argmin(1)]
    b = np.cross(x, ref)
    b /= norm(b)[:, None]
    r = half*np.sqrt(2)/np.sqrt(1+np.maximum(np.abs(u)-half, 0)**2+
                                np.maximum(np.abs(v)-half, 0)**2)
    return x, np.stack((b, np.cross(x, b), x), 1), np.stack((r, .5*r*r, r, .5*r*r), 1)


def extent(j, r):
    d = 1 if j.shape[1] == 2 else 2
    return norm(j[:, :d])*r[:, :1] + norm(j[:, d:])*r[:, 1:2]


def hidden(state, layer):
    """Softplus(y) = Softplus(center) + slope*(y-center) + residual."""
    x, error, j, dj, r, tape = state
    w, b, act = layer
    if not isinstance(act, torch.nn.Softplus):
        raise ValueError('This check requires a smooth Softplus model.')
    x = x @ w + b
    j = j @ w
    err = error @ abs(w)
    dj = dj @ abs(w)
    rad = err + extent(j, r)
    lo, hi = act.beta*(x-rad), act.beta*(x+rad)
    lower = expit(lo)
    upper = np.where(hi >= act.threshold, 1., expit(hi))
    slope = .5*(upper+lower)
    delta = .5*(upper-lower)
    offset = np.log1p(np.exp(-act.threshold))/act.beta
    val = np.logaddexp(0., act.beta*x)/act.beta
    remainder = slope*err + delta*rad + offset
    local = (abs(j)+dj)*delta[:, None, :]
    tape = tape + [(w, slope, local)]
    return val, remainder, slope[:, None, :]*j, slope[:, None, :]*dj + local, r, tape


def select(state, pick):
    x, error, j, dj, r, tape = state
    return (x[pick], error[pick], j[pick], dj[pick], r[pick],
            [(w, slope[pick], local[pick]) for w, slope, local in tape])


def output(state, layer, tight=True):
    """Bound derivative error as a sum of locally injected uncertainties."""
    x, error, j, dj, r, tape = state
    w, b = layer
    jac = j @ w
    bound = error @ abs(w) + extent(jac, r)
    if tight:
        ds = 0.
        back = w.T
        for i in range(len(tape)-1, -1, -1):
            a, slope, local = tape[i]
            ds = ds + local @ abs(back).swapaxes(-1, -2)
            if i:
                back = (back*slope[:, None]) @ a.T
    else:
        ds = dj @ abs(w)
    d = 1 if jac.shape[1] == 2 else 2
    moving = (r[:, 2:3]*(norm(jac[:, d:])+norm(ds[:, d:])) +
              r[:, 3:]*(norm(jac[:, :d])+norm(ds[:, :d])))
    return x @ w+b, bound, jac[:, :d], ds[:, :d]+moving[:, None]


def sv2(j):
    """Closed form singular values of a batch of 2x2 matrices."""
    a, b = j[:, 0].T
    c, d = j[:, 1].T
    x, y = np.hypot(a+d, b-c), np.hypot(a-d, b+c)
    return .5*(x-y), .5*(x+y)

def inspect(name, cells, half, model, margin, floor):
    if not np.isfinite([margin,floor]).all() or min(margin,floor)<0:
        raise ValueError('Use finite, nonnegative margin and singular value threshold.')
    common, gate, experts = model
    x, Q, r = frame(name, cells, half)
    state = x, np.zeros_like(x), Q, np.zeros_like(Q), r, []
    for layer in common:
        state = hidden(state, layer)
    s, ds, jg, rg = output(hidden(state, gate[0]), gate[1], tight=False)
    possible = (s+ds >= (s-ds).max(1, keepdims=True)-margin)
    if not np.isfinite(s+ds).all() or not possible.any(1).all():
        raise FloatingPointError('Invalid gate enclosure or missing candidate.')
    safe = np.ones(len(x), bool)
    if name == 'circle':
        # At most two relevant logits in each final interval. Every difference
        # must either avoid 0,+-margin, or be strictly monotone on the interval.
        safe &= possible.sum(1) <= 2
        for k in range(len(experts)):
            for l in range(k):
                v = abs(s[:, k]-s[:, l])
                near = np.minimum(v, abs(v-margin)) <= ds[:, k]+ds[:, l]
                monotone = abs(jg[:, 0, k]-jg[:, 0, l]) > rg[:, 0, k]+rg[:, 0, l]
                safe &= ~(possible[:, k] & possible[:, l] & near & ~monotone)
    signed = np.full_like(s, np.nan)
    for k, (layer, last) in enumerate(experts):
        ids = np.flatnonzero(possible[:, k])
        if len(ids) == 0:
            continue
        sub = hidden(select(state, ids), layer)
        _, _, jac, err = output(sub, last)
        if name == 'circle':
            center, delta = jac[:, 0, 0], err[:, 0, 0]
        else:
            center, delta = sv2(jac)[0], sv2(err)[1]
        # Weyl's inequality, with a componentwise error bound dominating
        # every possible Jacobian perturbation in spectral norm.
        lower = abs(center)-delta
        signed[ids, k] = np.sign(center)*lower
        safe[ids] &= lower > floor
    return safe, signed


def circle_routes(model, ends, margin):
    common, gate, _ = model
    angles = np.sort(ends)
    q = np.stack((np.cos(angles), np.sin(angles)), 1)
    for w, b, layer in common+gate[:1]:
        q = np.logaddexp(0., layer.beta*(q @ w+b))/layer.beta
    w, b = gate[1]
    logits = q @ w + b
    delta = logits.max(1, keepdims=True)-logits
    for label, value in [('A', 0), ('U', margin)]:
        use = delta <= value
        changes = use & ~np.roll(use, 1, axis=0)
        print(label, 'arc counts', changes.sum(0).tolist(), 'full', np.flatnonzero(use.all(0)).tolist())


def run(name, tag, margin, depth, batch, start, floor):
    if (not np.isfinite([margin,floor]).all() or min(depth,margin,floor)<0
            or batch<1 or start<16):
        raise ValueError('Invalid grid, depth, margin, floor or batch size.')
    tic = time.time()
    net = load(name, tag).double().eval()
    model = layers(net, name)
    if name == 'circle':
        half = np.pi/start
        cells = ((np.arange(start)+.5)*2*half)[:, None]
        offsets = np.array([[-1.], [1.]])
    elif name == 'sphere':
        half = 1./start
        line = (np.arange(start)+.5)*2*half-1
        cells = np.stack(np.meshgrid(np.arange(6), line, line), axis=-1).reshape(-1, 3)
        offsets = np.array([[0, a, b] for a in [-1, 1] for b in [-1, 1]])
    else:
        half = np.pi/start
        u = (np.arange(start)+.5)*2*half
        v = u-np.pi if name == 'mobius' else u
        cells = np.stack(np.meshgrid(u, v), axis=-1).reshape(-1, 2)
        offsets = np.array([[a, b] for a in [-1, 1] for b in [-1, 1]])
    minima = np.full(len(model[2]), np.inf)
    signs = np.zeros((len(minima), 2), dtype=int)
    ends = []
    leaves = 0
    for level in range(depth+1):
        failed = []
        for i in range(0, len(cells), batch):
            block = cells[i:i+batch]
            ok, signed = inspect(name, block, half, model, margin, floor)
            passed = signed[ok]
            if len(passed):
                radius = np.where(np.isnan(passed), np.inf, abs(passed))
                minima = np.minimum(minima, radius.min(0))
                signs += np.stack(((passed < 0).sum(0), (passed > 0).sum(0)), axis=1)
                if name == 'circle':
                    ends.append(block[ok, 0] - half)
            leaves += int(ok.sum())
            failed.append(block[~ok])
        failed = np.concatenate(failed)
        print(tag, name, 'level', level, 'half', half, 'tested', len(cells), 'refine',
              len(failed), 'seconds', round(time.time()-tic, 3), flush=True)
        if not len(failed) or level==depth:
            break
        half /= 2
        cells = (failed[:, None]+offsets[None]*half).reshape(-1, cells.shape[1])
    print('resolved', leaves, 'unresolved', len(failed), 'signs -/+ per expert',
          signs.tolist(), 'sigma lower on resolved', minima.tolist())
    if name=='circle' and not len(failed):
        circle_routes(model, np.concatenate(ends), margin)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tag')
    parser.add_argument('name', choices=['circle', 'sphere', 'torus', 'mobius', 'klein'])
    parser.add_argument('--margin', type=float, default=.5)
    parser.add_argument('--depth', type=int, default=8)
    parser.add_argument('--batch', type=int, default=512)
    parser.add_argument('--start', type=int, default=32)
    parser.add_argument('--floor', type=float, default=.05)
    args = parser.parse_args()
    torch.set_num_threads(1)
    print(args)
    run(**vars(args))
