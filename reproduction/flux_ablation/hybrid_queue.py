from reproduction.flux_ablation import queue as q
from reproduction.flux_ablation.design import R
EXT=['map.shortprobe','map.fusion','protected.old','map.smoothunion','map.contrastunion']
def ready():
    jobs=[q.job('paired',i) for i in range(0,8,2) if not q.done(q.job('paired',i))]
    for m in ['map.hybrid','map.hybrid.Q']:
        for i in (0,4):
            j=q.job('judge','dev',m,i)
            if all(q.done(q.job('paired',k)) for k in [i,i+2]) and not q.done(j):jobs.append(j)
    return jobs+q.stage_jobs('dev',EXT)+([] if q.done('bench10') else ['bench10'])
if __name__=='__main__':
    q.ready=ready
    q.dispatch()
