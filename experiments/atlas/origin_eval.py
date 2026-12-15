"""Test the representation and each neural chart on independent analytic grids."""
import argparse

import torch

from origin_charts import read
from origin_fit import BottleneckNet
from pilot import OUT, SHAPES, load, smooth
from report import table
from origin_geometry import geometry
import topology


def rms(x):
    return x.square().mean().sqrt()


def split_gain(jac, frame, lift):
    """RMS gain per unit direction, separated into tangent and two normal spaces."""
    d, width = frame.shape[-1], lift.shape[-1]
    if not 0 < d < width < jac.shape[-1]:
        raise ValueError('Expected intrinsic < native < ambient dimension')
    along = jac @ frame
    tangent = along.square().sum((1,2))
    native = (jac @ lift).square().sum((1,2))
    total = jac.square().sum((1,2))
    def gain(energy,count):
        return (energy.mean().clamp_min(0)/count).sqrt().item()
    return gain(tangent,d),gain(native-tangent,width-d),gain(total-native,jac.shape[-1]-width)


@torch.no_grad()
def representation(base,name,seed,n=32):
    # True embedding and tangents are used only to test the frozen network.
    native, basis = topology._mesh(name,n*n if name=='circle' else n)[:2]
    lift = torch.from_numpy(topology.ManifoldDataset(name,high_dim=64,seed=seed).projection_matrix).double()
    x = torch.from_numpy(native) @ lift.T
    frame = torch.linalg.qr(lift @ torch.from_numpy(basis)).Q
    lift = torch.linalg.qr(lift).Q
    def encode(u):
        return base.encode(.99*u,u.new_full((len(u),1),.99))
    h = encode(x)
    y = base.decode(h)
    def derivative(u):
        code = encode(u[None])
        return torch.cat((code,base.decode(code)),1)[0]
    jac = torch.cat([torch.func.vmap(torch.func.jacrev(derivative))(u) for u in x.split(32)])
    jh,jy = jac.chunk(2,dim=1)
    gt,gn,go = split_gain(jh,frame,lift)
    rt,rn,ro = split_gain(jy,frame,lift)
    radius = rms((x-x.mean(0)).norm(dim=1))
    gain = rms((h-h.mean(0)).norm(dim=1))/radius
    secants = torch.pdist(h)/torch.pdist(x)/gain
    stretch = torch.linalg.svdvals(jh @ frame)/gain
    err = (jy @ frame-frame).square().sum(1).mean(1).sqrt()
    return dict(points=len(x),pairs=len(secants),h_tangent=gt,h_native=gn,h_ambient=go,
                native_ratio=gn/gt,ambient_ratio=go/gt,stretch_min=float(stretch.min()),
                stretch_max=float(stretch.max()),stretch_rmse=float(rms(stretch-1)),
                secant_min=float(secants.min()),secant_max=float(secants.max()),
                secant_rmse=float(rms(secants-1)),p1_nrmse=float(rms((y-x).norm(dim=1))/radius),
                inverse_c1=float(rms(err)),inverse_c1_max=float(err.max()),
                inverse_tangent=rt,inverse_native=rn,inverse_ambient=ro)


def evaluate(name,mode,seed,args):
    p = OUT/args.tag/mode/f's{seed}'
    dest = p/f'{name}.csv'
    if dest.exists():
        raise FileExistsError(dest)
    p.mkdir(exist_ok=True,parents=True)
    ck = read(args.source,name,mode,seed,args.data_seed)
    base = smooth(BottleneckNet(64),18.)
    base.load_state_dict(ck['model'])
    metrics = representation(base.eval().double(),name,args.data_seed)
    print('PHASE1',name,mode,metrics,flush=True)
    table(p/f'{name}_features.csv',[dict(**ck['meta'],**metrics)])
    rows = []
    for probe in args.probes:
        tag = f'{args.charts}/{probe}/{mode}/s{seed}'
        model = load(name,tag).double()
        for key,t in model.autoencoder.state_dict().items():
            if not key.startswith('decoder.') and not torch.equal(base.state_dict()[key],t):
                raise ValueError(f'Encoder mismatch: {key}')
        result = geometry(model,name,args.data_seed,args.grid)
        print('EVAL',name,mode,seed,probe,*(result[k] for k in
              ('soft','hard','U_overlap_pairs','seam_c1_p95')),flush=True)
        rows.append(dict(name=name,mode=mode,seed=seed,probe=probe,data_seed=args.data_seed,**result))
    table(dest,rows)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('source')
    p.add_argument('charts')
    p.add_argument('mode',choices=('clean','diffusion'))
    p.add_argument('name',choices=SHAPES)
    p.add_argument('--seed',type=int,required=True)
    p.add_argument('--data-seed',type=int,default=1)
    p.add_argument('--probes',nargs='+',default=['transfer','reset','unaligned'])
    p.add_argument('--grid',type=int,default=96)
    args = p.parse_args()
    torch.set_num_threads(1)
    evaluate(args.name,args.mode,args.seed,args)
