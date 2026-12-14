"""Apply the same two chart selection rules without using mesh topology for fitting."""
import torch

from bounded_study import mesh
from chart_selection import apply,assignments,choose
from direction_mesh import main


def compare(net,x):
    fitted,_ = mesh(net,x)
    idx = torch.arange(len(x),device=x.device)
    records = choose(fitted,x,x,idx,[])
    selection = assignments(records,fitted['base'].moe.n_experts)
    return dict(base=fitted['base'],**{k:apply(fitted,v) for k,v in selection.items()}),records


if __name__=='__main__':
    main(compare)
