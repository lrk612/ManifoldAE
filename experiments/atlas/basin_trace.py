"""Follow a short physical arc between two fixed pre-penalty collision points."""
import argparse

import torch

from basin_fit import model
from basin_tangent import trained
from pilot import OUT
from report import rows,table
from topology import ManifoldDataset
from transition import _features,_native


@torch.no_grad()
def trace(net,name,lift,record):
    expert = net.moe.experts[int(record['expert'])]
    start,end = [torch.tensor([float(record[f+str(i)]) for f in ('u','v')],dtype=torch.double)
                 for i in (0,1)]
    t = torch.linspace(-.25,1.25,193,dtype=torch.double)
    q = start+t[:,None]*(end-start)
    eye = torch.eye(2,dtype=torch.double)

    def encode(q):
        x = _native(name,q)@lift
        h = _features(net,x)
        return x,expert.encoder(h)
    (x,z),(dx,dz) = torch.func.jvp(encode,(q,),(eye[0].repeat(len(t),1),))
    _,(dy,dw) = torch.func.jvp(encode,(q,),(eye[1].repeat(len(t),1),))
    J = torch.stack((dz,dw),2)
    jac = torch.linalg.det(J)
    y = net.autoencoder.decode(expert.decoder(z))
    logits = net.moe.gate(_features(net,x))
    k = int(record['expert'])
    gap = logits[:,k]-torch.cat((logits[:,:k],logits[:,k+1:]),1).amax(1)
    line = x[160]-x[32]
    torch.testing.assert_close(line.norm(),x.new_tensor(float(record['x_distance'])),rtol=1.e-7,atol=1.e-10)
    ab = (y-x[32])@line/line.square().sum()
    real = (x-x[32])@line/line.square().sum()
    norm = torch.stack((dx,dy),2)
    r = torch.linalg.qr(norm).R
    s = torch.linalg.svdvals(J@torch.linalg.inv(r))[:,-1]
    return [dict(fraction=float(t[i]),u=float(q[i,0]),v=float(q[i,1]),margin=float(gap[i]),
                 target=float(real[i]),decoded=float(ab[i]),determinant=float(jac[i]),
                 sigma_min=float(s[i]),z1=float(z[i,0]),z2=float(z[i,1]),
                 error=float((x[i]-y[i]).norm())) for i in range(len(t))]


def run(tag,tail=False):
    folder = OUT/tag
    folder.mkdir(exist_ok=True,parents=True)
    if (folder/'trace.csv').exists():
        raise FileExistsError(folder/'trace.csv')
    output = []
    for f in sorted((OUT/'basinJetFold').glob('*/fold.csv')):
        for row in rows(f):
            if row['arm']!='source' or row['collision']!='1':
                continue
            name = row['name']
            if tail and name!='klein':
                continue
            lift = torch.from_numpy(ManifoldDataset(name,high_dim=64,seed=int(row['data_seed'])).projection_matrix).T.double()
            root = 'basinTail' if tail else 'basinTangent'
            for arm,net in [('source',model(OUT/'basinFit'/f.parent.name,name)),
                            ('tail' if tail else 'tangent',trained(OUT/root/f.parent.name,name))]:
                values = trace(net.double(),name,lift,row)
                if arm=='source':
                    margins = [v['margin'] for v in values]
                    if any(abs(values[32][z]-values[160][z])>1.e-10 for z in ('z1','z2')):
                        raise ValueError('Changed witness')
                elif not all(abs(v['margin']-g)<1.e-9 for v,g in zip(values,margins)):
                    raise ValueError('Changed gate')
                meta = {k:row[k] for k in ('name','seed','phase','trial','expert','both_top')}
                if not tail or arm=='tail':
                    output.extend(dict(**meta,arm=arm,**v) for v in values)
    table(folder/'trace.csv',output)


if __name__=='__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('tag')
    p.add_argument('--tail',action='store_true')
    torch.set_num_threads(1)
    run(**vars(p.parse_args()))
