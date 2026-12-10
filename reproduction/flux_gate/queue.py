import sys,time,os
from reproduction.flux_ablation import queue as q
from reproduction.flux_ablation.design import R, D, read, save
OUT=R/'gate_screen'
MAIN=['map.pow2.Q','map.tight.Q','map.pres.Q']
BACK='map.pres_pow2.Q'
CAL='peakcal'
def ready():
    jobs=q.stage_jobs('dev',MAIN if q.done(CAL) else MAIN[:2])
    if not q.done(CAL):return [CAL,*jobs]
    if jobs:return jobs
    from reproduction.flux_ablation.evaluate import summary
    methods=MAIN.copy()
    s=summary('dev',methods) if not (OUT/'primary.json').exists() else read(OUT/'primary.json')
    if not (OUT/'primary.json').exists():save(OUT/'primary.json',s)
    c=s[MAIN[-1]]
    if c['negative_cosine']<.960 or abs(c['retain_m_delta'])>.30:
        methods.append(BACK)
        jobs=q.stage_jobs('dev',[BACK])
        if jobs:return jobs
    sel=OUT/'selection.json'
    if not sel.exists():
        s=summary('dev',methods)
        eligible=[m for m,v in s.items() if v['implicit_residual_n']==9 and v['implicit_residual']==0 and v['implicit_s']<=57.5 and v['negative_cosine']>=.960 and abs(v['retain_m_delta'])<=.30]
        winner=min(eligible,key=lambda m:(abs(s[m]['retain_m_delta']),-s[m]['negative_cosine'],s[m]['implicit_s'],m)) if eligible else None
        save(sel,dict(winner=winner,eligible=eligible,results=s))
    winner=read(sel)['winner']
    return q.stage_jobs('test',[winner]) if winner else []

if __name__=='__main__':
    if '--job' in sys.argv:
        job=sys.argv[-1]
        if job==CAL:
            from reproduction.flux_gate.experiment import calibrate
            calibrate()
        elif job.startswith('render__'):
            from reproduction.flux_gate.experiment import GateRenderer
            _,split,m,start=job.split('__')
            worker=GateRenderer()
            for i in range(int(start),int(start)+4):worker.group(split,m,i)
        else:
            q.runjob(job)
            sys.exit(0)
        save(D/(job+'.json'),dict(completed=time.time(),device=os.getenv('CUDA_VISIBLE_DEVICES')))
    else:
        q.M='reproduction.flux_gate'
        q.ready=ready
        original=q.memory_mib
        q.memory_mib=lambda j:44*1024 if j==CAL else original(j)
        q.dispatch()
