"""Evaluate margin-based inverse fits on independent meshes."""
from chart_regression import install
from direction_mesh import main
from gate_direction import fit
from observed_step import variants


def prepare(net,x):
    ref = variants(net,x)[0]['raw_safe']
    maps,log = fit(ref,x)
    return dict(base=ref,**{tag:install(ref,m,x.size(1)) for tag,m in maps.items()}),log


if __name__=='__main__':
    main(prepare)
