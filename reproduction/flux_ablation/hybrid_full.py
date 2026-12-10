"""Frozen paired FLUX test with the existing three-device dispatcher."""
import hashlib
from itertools import zip_longest
from reproduction.flux_ablation import queue
from reproduction.flux_ablation.design import R, TEST, K, cases, read, save, Path

METHODS = ['map.hybrid', 'map.hybrid.Q']
OUT = R / 'hybrid_full'

def freeze():
    paths = [R / 'fit.pt', *(Path(__file__).with_name(s + '.py') for s in ('design','render','evaluate','fit','queue','hybrid_full'))]
    spec = dict(methods=METHODS, controls=['base','uniform.off','map.old'], model='FLUX.1-schnell',
                resolution=512, steps=4, beta=2, images_per_method=4800, max_gpus=3,
                cases=[list(cases('test', i)) for i in range(len(TEST))],
                entity_templates=list(range(0,80,4)), entity_draw=0, fid_category='retain',
                sha256={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    file = OUT / 'freeze.json'
    if file.exists():
        assert read(file) == spec, 'Frozen protocol differs'
    else:
        save(file, spec)

def ready():
    jobs = [queue.stage_jobs('test',[m]) for m in METHODS]
    return [j for row in zip_longest(*jobs) for j in row if j]

if __name__ == '__main__':
    freeze()
    queue.ready = ready
    queue.dispatch()
    from reproduction.flux_ablation.hybrid_full_report import report
    report()
