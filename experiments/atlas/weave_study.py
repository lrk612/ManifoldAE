"""Fixed collisions, observed graph, held-out errors and clipped analytic meshes."""
import torch

from echo_edges import build
from echo_probe import account,diagnose
from report import table
from sector_split_eval import band
from slope_fit import OUT,arguments,digest,key
from slope_gate import probes
from slope_pairs import observations
from verify import encode
from weave_fit import Gate,gap,prepare,scores


TEST = 451198


def replay(net,tracks,stem,w,scale,radius,params):
    for site,x in probes(tracks,stem):
        prior,_,error,_,risk = diagnose(net,x,w,scale,radius)
        k = site['expert']
        for policy,theta in params.items():
            s = scores(prior,risk,theta)
            i,j = s.argmax(1).tolist()
            common = band(s).all(0)
            good = bool(max(error[0,i],error[1,j])<=.05)
            yield dict(**site,policy=policy,test_seed=451195,left=i,right=j,original=int(i==j==k),
                       shared=int(common[k]),different=int(i!=j),accurate=int(good),
                       removed=int(not common[k] and good and i!=j),error_a=float(error[0,i]),
                       error_b=float(error[1,j]),risk_a=float(risk[0,k]),risk_b=float(risk[1,k]),
                       margin_a=float(s[0].max()-s[0,k]),margin_b=float(s[1].max()-s[1,k]))


def check_mesh(faces,s,z,info):
    import disk
    for region,margin in [('A',0.),('U',.5)]:
        for k in range(s.size(1)):
            row = disk.check(faces,s.numpy(),z[:,k],k,margin)
            if row is None:
                row = dict(expert=k,margin=margin,pl_pass=0,pieces=0)
            yield dict(**info,domain=region,**row)


@torch.no_grad()
def run(tag,name,data_seed,seed,mode,trial):
    args = name,data_seed,seed,mode,trial
    stem = key(*args)
    dest = OUT/tag/stem
    dest.mkdir(parents=True,exist_ok=False)
    ds,net,w,scale,radius,params = prepare(args)
    train = ds.high.contiguous().double()
    a,_,err,_,r = diagnose(net,train,w,scale,radius)
    meta = dict(name=name,stem=stem,data_seed=data_seed,seed=seed,phase=mode,trial=trial,
                k=a.size(1),weight=digest(w),observations=digest(ds.high))
    lorenz = name=='lorenz'
    if lorenz:
        tracks = observations(ds,TEST)
        points = tracks.original.flatten(0,1)
        if mode=='diffusion':
            fixed = [dict(**meta,**v) for v in replay(net,tracks,stem,w,scale,radius,params)]
            table(dest/'fixed.csv',fixed)
    else:
        from disk import _mesh
        mesh = _mesh(name,192**2 if name=='circle' else 192)
        faces = mesh[2 if name=='circle' else 4]
        points = torch.from_numpy(mesh[0]@ds.projection_matrix.T)
    prior,y,error,_,risk = diagnose(net,points,w,scale,radius)
    h = torch.cat([encode(net,u) for u in points.split(1024)])
    if not lorenz:
        z = torch.stack([m.encoder(h) for m in net.moe.experts],1).numpy()
    evaluate = build(points,10 if lorenz else 0)
    before = scores(prior,risk,params['metric'])
    summary,details = [],[]
    identity = digest(points)
    for policy,theta in params.items():
        train_s = scores(a,r,theta)
        eligible = band(train_s)&(err<=.05)
        s = scores(prior,risk,theta)
        test = Gate(net,w,scale,theta)(h[:256])
        torch.testing.assert_close(test,s[:256],atol=1.e-8,rtol=1.e-8)
        soft,hard = account(points,y,s,radius)
        info = dict(**meta,policy=policy,test_seed=TEST if lorenz else 0,states=identity)
        metrics = evaluate(error,before,s)
        if metrics.pop('k')!=meta['k']:
            raise ValueError('Inconsistent expert count')
        beta,alpha,multiplier = theta.tolist()
        if not lorenz:
            details.extend(check_mesh(faces,s,z,info))
        summary.append(dict(**info,**metrics,beta=beta,alpha=alpha,multiplier=multiplier,
                            train_overlap=int((gap(train_s)<.5).sum()),
                            train_double_ok=int((eligible.sum(1)>1).sum()),
                            train_n=len(train),soft=soft,hard=hard))
        print(stem,policy,theta.tolist(),hard,metrics['after_overlap'],flush=True)
    table(dest/'summary.csv',summary)
    if details:
        table(dest/'mesh.csv',details)


if __name__=='__main__':
    torch.set_num_threads(1)
    run(**vars(arguments().parse_args()))
