"""Replay a fixed-shape training step or run it eagerly on CPU."""
import time

import numpy as np
import torch


def optimize(step, optimizer, rates, steps, name, anneal=None, floor=.025, every=1000):
    if steps<6:
        raise ValueError('Provide at least 6 optimizer updates.')
    start = time.monotonic()
    device = optimizer.param_groups[0]['params'][0].device
    use_graph = device.type=='cuda'
    stream = torch.cuda.Stream(device=device) if use_graph else None
    if use_graph:
        stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(5):
            step()
        if use_graph:
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                parts = step()
        for idx in range(5,steps):
            if idx%50==0:
                s = idx/steps
                decay = floor+(1-floor)*(.5+.5*np.cos(np.pi*s))
                for group,rate in zip(optimizer.param_groups,rates):
                    group['lr'].fill_(decay*rate)
                if anneal is not None:
                    anneal(s)
            if use_graph:
                graph.replay()
            else:
                parts = step()
            if (idx+1)%every==0 or idx+1==steps:
                print(name,idx+1,np.round(parts.cpu().numpy(),7),round(time.monotonic()-start,1),flush=True)
        if not torch.isfinite(parts).all():
            raise FloatingPointError(name)
    if use_graph:
        torch.cuda.current_stream().wait_stream(stream)
