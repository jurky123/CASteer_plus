"""Counterbalanced benchmark with existing prompts; times exclude image loading and saving."""
from contextlib import ExitStack
import os
from reproduction.flux_analysis.trace import acquire, OUT
from reproduction.flux_ablation.design import K, save


def run():
    from reproduction.flux_ablation.render import Renderer
    import torch
    methods=["uniform.off","map.old","map.hybrid","map.hybrid.Q"]
    worker=Renderer()
    for method in methods:
        worker.render("dev",method,0,benchmark_kind="implicit")
    worker.render("dev","map.hybrid.Q",0,benchmark_kind="mixed")
    rows=[]
    for i in range(4):
        for j,kind in enumerate(K):
            start=(j+i)%4
            for order,m in enumerate(methods[start:]+methods[:start]):
                sec=worker.render("dev",m,i,benchmark_kind=kind)
                rows.append(dict(method=m,template=i,kind=kind,order=order,seconds=sec,
                                 probe_calls=worker.sp.probe_calls,device=torch.cuda.get_device_name(0),
                                 uuid=os.environ["CUDA_VISIBLE_DEVICES"]))
            save(OUT/"timing.json",rows)
            print("template",i,kind,len(rows),flush=True)


if __name__=="__main__":
    with ExitStack() as locks:
        acquire(locks)
        run()
