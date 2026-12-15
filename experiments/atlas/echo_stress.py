"""Klein-only evaluation on an offset grid. Analytic directions never enter training."""
import torch

from basin_fit import arguments,key,model
from echo_head import check,restore
from manifolds.datasets import ManifoldDataset
from pilot import OUT
from report import table
from transition import _native
from verify import encode


def grid(n,device):
    if n<4:
        raise ValueError('Expected at least four points per axis')
    i = torch.arange(n*n,device=device)
    q = torch.stack((i//n,i%n),1).double()
    q = (q+q.new_tensor([.25,.5]))/n
    # Same diagonals as topology._mesh. Across the u seam, v maps to 1-v.
    cells = i.view(n,n)
    across = cells.roll(-1,0)
    across[-1] = cells[0].flip(0)
    right = torch.stack((cells.roll(-1,1),across,across.roll(-1,1))).flatten()
    left = i.repeat(3)
    return q,(left,right,(left//n==n-1)&(right//n==0))


def jet(net,q,lift):
    # Native Klein coordinate lines are orthogonal. Differentiate both unit
    # directions, including the .99 input scaling, without a PCA frame.
    p = q.repeat_interleave(2,dim=0)
    basis = torch.eye(2,dtype=p.dtype,device=p.device).repeat(len(q),1)
    x,dx = torch.func.jvp(lambda u:_native('klein',u),(p,),(basis,))
    dx = dx/dx.norm(dim=1,keepdim=True)
    def coordinates(points):
        h = encode(net,points)
        return h,torch.stack([e.encoder(h) for e in net.moe.experts],1)
    (h,_),(_,dz) = torch.func.jvp(coordinates,(x@lift,),(dx@lift,))
    return net.moe.gate(h[::2]),dz.reshape(len(q),2,-1,2).permute(0,2,3,1)


def summary(q,edges,j,gap,mask):
    ids = torch.where(mask)[0]
    left,right,join = edges
    active = mask[left]&mask[right]
    join = join[active]
    lo,hi = left[active],right[active]
    # Singular values from a 2x2 determinant and the well-conditioned larger root.
    a,b,c,d = j.flatten(1).unbind(1)
    det = a*d-b*c
    high = .5*(torch.hypot(a+d,b-c)+torch.hypot(a-d,b+c))
    small = det.abs()/high.clamp_min(torch.finfo(j.dtype).tiny)
    flips = det[lo]*det[hi]*torch.where(join,-1,1)<0
    row = dict(vertices=len(ids),edges=len(lo),flips=int(flips.sum()),
               join_edges=int(join.sum()),join_flips=int((join&flips).sum()),
               zeros=int((det[ids]==0).sum()))
    if len(ids):
        worst = ids[small[ids].argmin()]
        row.update(sigma_min=float(small[worst]),u=float(q[worst,0]),v=float(q[worst,1]),
                   gap=float(gap[worst]),det=float(det[worst]))
    if len(lo):
        x,y = j[lo],j[hi]
        y[join,:,1] *= -1
        denom = x.norm(dim=1)*y.norm(dim=1)
        valid = denom>0
        if valid.any():
            row['cos_min'] = float(((x*y).sum(1)[valid]/denom[valid]).clamp(-1,1).min())
        row['jump_max'] = float((x-y).flatten(1).norm(dim=1).max())
    return row


@torch.no_grad()
def measure(net,n,lift):
    q,edges = grid(n,lift.device)
    s,j = [torch.cat(parts) for parts in zip(*(jet(net,b,lift) for b in q.split(4096)))]
    if not torch.isfinite(s).all() or not torch.isfinite(j).all():
        raise ArithmeticError('Nonfinite chart probe')
    gap = s.amax(1,keepdim=True)-s
    winner = s.argmax(1)
    records = []
    for k in range(s.size(1)):
        for domain,mask in [('A',winner==k),('U',gap[:,k]<.5)]:
            row = summary(q,edges,j[:,k],gap[:,k],mask)
            records.append(dict(domain=domain,expert=k,**row))
    return records


def run(tag,name,data_seed,seed,mode,trial,grid=512,device='cuda'):
    if name!='klein':
        raise ValueError('Expected Klein')
    stem = key(name,data_seed,seed,mode,trial)
    dest = OUT/tag/stem
    if (dest/'fine.csv').exists():
        raise FileExistsError(dest)
    base = model(OUT/'basinFit'/stem,name).double()
    lift = ManifoldDataset(name,high_dim=64,seed=data_seed).projection_matrix
    lift = torch.from_numpy(lift.T).to(device=device,dtype=torch.double)
    arms = dict(source=None,center='echoHead',ring='echoHead')
    if (OUT/'echoDense'/stem).is_dir():
        arms.update(dense='echoDense',buffer='echoDense')
    cache,records = [],[]
    for arm,root in arms.items():
        net = restore(OUT/root/stem,name,arm) if root else base
        check(base,net)
        head = torch.cat([e.encoder[-1].weight.detach().flatten() for e in net.moe.experts])
        rows = next((r for w,r in cache if torch.equal(w,head)),None)
        if rows is None:
            # Constant shifts of the final coordinates leave these derivatives unchanged.
            rows = measure(net.to(device),grid,lift)
            net.cpu()
            cache.append((head,rows))
        records.extend(dict(name=name,data_seed=data_seed,seed=seed,mode=mode,trial=trial,
                            arm=arm,grid=grid,**r) for r in rows)
    dest.mkdir(exist_ok=True,parents=True)
    table(dest/'fine.csv',records)


def validate(r,n):
    v,e,f,seam,twist,z = (int(r[k]) for k in
                             ('vertices','edges','flips','join_edges','join_flips','zeros'))
    s,u,t,g,d,c,j = (float(r[k]) for k in
                     ('sigma_min','u','v','gap','det','cos_min','jump_max'))
    if not (int(r['grid'])==n and 0<v<=n*n and 0<e<=3*v and 0<=f<=e and
            0<=twist<=min(seam,f) and seam<=min(2*n,e) and f-twist<=e-seam and
            0<=z<=v and (z>0)==(s==0) and 0<=s*s<=abs(d)+1.e-12<float('inf') and
            s>=0 and 0<=g<.5 and (r['domain']=='U' or g==0) and -1<=c<=1 and
            0<=j<float('inf') and 0<=u<1 and 0<=t<1 and u*n%1==.25 and t*n%1==.5):
        raise ValueError(f'Invalid Klein probe {r}')


def collect(root):
    """Pair all seven held-out grids with the training-selected coordinate heads."""
    import echo_rank_report
    from report import rows
    heads = {}
    for r in echo_rank_report.collect(root)['head_training']:
        if r['name']=='klein':
            group = heads.setdefault(r['stem'],{})
            group[r['arm'],r['expert']] = r
            group['source',r['expert']] = dict(r,same_head=1,same_model=1)
    fine = root/'echoFine'
    if len(heads)!=7 or {p.parent.name for p in fine.glob('*/fine.csv')}!=set(heads):
        raise ValueError('Unexpected Klein groups')
    result = []
    for stem,training in sorted(heads.items()):
        batch = rows(fine/stem/'fine.csv')
        records = {(r['arm'],r['expert'],r['domain']):r for r in batch}
        if len(records)!=len(batch) or set(records)!={(a,k,d) for a,k in training for d in ('A','U')}:
            raise ValueError(f'Missing or duplicate chart in {stem}')
        for (a,k,domain),r in records.items():
            validate(r,512)
            t,base = training[a,k],records['source',k,domain]
            if (any(r[f]!=t[f] for f in ('name','data_seed','seed','mode','trial')) or
                any(r[f]!=base[f] for f in ('vertices','edges','join_edges')) or
                (t['same_head'] and r!=dict(base,arm=a))):
                raise ValueError(f'Unpaired chart in {stem}')
            if domain=='A':
                other = records[a,k,'U']
                if any(int(r[f])>int(other[f]) for f in
                       ('vertices','edges','flips','zeros','join_edges','join_flips')) or (
                       float(r['sigma_min'])<float(other['sigma_min'])):
                    raise ValueError(f'Winner not contained in candidate band in {stem}')
            result.append(dict(**r,stem=stem,cohort=t['cohort'],phase=t['phase'],
                               same_head=t['same_head'],same_model=t['same_model']))
        if sum(int(r['vertices']) for r in batch if r['domain']=='A' and r['arm']=='source')!=512**2:
            raise ValueError(f'Incomplete winner partition in {stem}')
    return result


if __name__=='__main__':
    torch.set_num_threads(1)
    p = arguments()
    p.add_argument('--device',default='cuda')
    p.add_argument('--grid',type=int,default=512)
    run(**vars(p.parse_args()))
