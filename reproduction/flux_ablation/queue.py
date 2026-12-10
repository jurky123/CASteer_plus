"""CPU-only dispatcher with crash-safe job leases inherited by GPU workers."""
import argparse,csv,fcntl,json,os,subprocess,sys,time
from pathlib import Path
from reproduction.flux_ablation.design import *
M='reproduction.flux_ablation'
L=R/'locks';LOG=R/'logs'
def job(*args):return '__'.join(map(str,args))
def done(j):return (D/(j+'.json')).exists()
def stage_jobs(split,ms):
    n=8 if split=='dev' else 80
    jobs=[]
    for m in ms:
        for i in range(0,n,4):
            r=job('render',split,m,i)
            if not done(r):jobs.append(r)
            elif not done(j:=job('judge',split,m,i)):jobs.append(j)
        if split=='test' and all(done(job('render',split,m,i)) for i in range(0,n,4)) and not done(j:=job('fid',split,m)):
            jobs.append(j)
    return jobs
def methods2():
    m=read(R/'selection1.json')['winner']
    return [m,m+'.Q']
def tests():return list(dict.fromkeys(['base','uniform.off','map.old',read(R/'frozen.json')['winner']]))
def ready():
    if not done('fit'):return ['fit',*stage_jobs('dev',['base'])]
    if not (R/'selection1.json').exists():
        return stage_jobs('dev',START) or ['select1']
    if not (R/'frozen.json').exists():
        return stage_jobs('dev',methods2()) or ['select2']
    if not (R/'final.csv').exists():return stage_jobs('test',tests()) or ['finish']
    return []
def lock(tag):
    f=(L/tag).open('a')
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:f.close();return
    return f
def runjob(j):
    a=j.split('__');kind=a[0]
    if kind=='fit':
        from reproduction.flux_ablation.fit import main
        main()
    elif kind=='bench10':
        from reproduction.flux_ablation.render import Renderer
        from reproduction.flux_ablation.design import K
        worker=Renderer();ms=['uniform.off','map.old','map.hybrid','map.hybrid.Q']
        worker.render('dev','map.hybrid',0,benchmark_kind='mixed')
        vals={m:{} for m in ms}
        for i,k in enumerate(K):
            for m in ms[i%4:]+ms[:i%4]:
                vals[m][k]=worker.render('dev',m,0,benchmark_kind=k)
        save(R/'hybrid'/'batch10.json',dict(template=0,draws=10,device=os.environ['CUDA_VISIBLE_DEVICES'],seconds_per_image=vals))
    elif kind=='paired':
        from reproduction.flux_ablation.render import Renderer
        worker=Renderer()
        methods=['uniform.off.repeat','map.old.repeat','map.hybrid','map.hybrid.Q']
        for i in range(int(a[1]),int(a[1])+2):
            for m in methods[i%4:]+methods[:i%4]:worker.render('dev',m,i)
    elif kind in ('render','judge'):
        _,split,m,idx=a;i=int(idx)
        if kind=='render':
            from reproduction.flux_ablation.render import Renderer
            worker=Renderer()
            for z in range(i,i+4):worker.render(split,m,z)
        else:
            from reproduction.flux_ablation.evaluate import Judge
            worker=Judge()
            for z in range(i,i+4):
                if split=='dev' or z%4==0:worker.score(split,m,z)
    else:
        from reproduction.flux_ablation.evaluate import select,fid,finish
        if kind=='fid':fid(*a[1:])
        elif kind=='select1':select('dev',START,[d+'.'+g for d in ('map','same_map') for g in ('old','smooth','contrast')],'selection1')
        elif kind=='select2':select('dev',list(dict.fromkeys(['base','map.old',*methods2()])),methods2(),'frozen')
        elif kind=='finish':finish(tests())
        else:raise ValueError(j)
    save(D/(j+'.json'),dict(completed=time.time(),device=os.environ.get('CUDA_VISIBLE_DEVICES')))
def memory_mib(j):
    kind,*args=j.split('__')
    if kind=='bench10':return 48*1024
    if kind=='paired':return 40*1024
    if kind=='render':
        return (48 if args[0]=='test' else 40)*1024
    return {'fit':44,'judge':24,'fid':6}[kind]*1024

def inventory():
    def smi(query):
        out=subprocess.check_output(['nvidia-smi',query,'--format=csv,noheader,nounits'],text=True,timeout=12)
        return [[v.strip() for v in row] for row in csv.reader(out.splitlines()) if row]
    devices=smi('--query-gpu=index,uuid,utilization.gpu,memory.free')
    # Exclude even currently idle devices reserved by Slurm jobs on this host.
    import re,socket
    records=subprocess.check_output(['scontrol','-d','-o','show','job'],text=True,timeout=12)
    reserved=set()
    for line in records.splitlines():
        if socket.gethostname().split('.')[0] not in line or not re.search(r'JobState=(RUNNING|COMPLETING|SUSPENDED|CONFIGURING)',line):continue
        matches=re.findall(r'IDX:([\d,-]+)',line)
        if not matches and re.search(r'(gres/|gres:)gpu',line):return devices,set()
        for val in matches:
            for span in val.split(','):
                ends=list(map(int,span.split('-')));reserved.update(range(ends[0],ends[-1]+1))
    return devices,{u for i,u,p,mem in devices if int(i) not in reserved}
def dispatch():
    for folder in [D,L,LOG]:folder.mkdir(parents=True,exist_ok=True)
    master=lock('scheduler');assert master,'dispatcher already active'
    procs={};failed={};oom_extra={};retry_at={};offsets={}
    while True:
        for j,p in list(procs.items()):
            if p.poll() is None:continue
            if p.returncode:
                with (LOG/(j+'.log')).open('rb') as f:
                    f.seek(offsets.get(j,0));tail=f.read()[-16384:].lower()
                if b'out of memory' in tail and j not in ('select1','select2','finish'):
                    oom_extra[j]=oom_extra.get(j,0)+4096
                    retry_at[j]=time.monotonic()+60
                else:failed[j]=failed.get(j,0)+1
            del procs[j]
        if any(x>=3 for x in failed.values()):
            save(R/'queue_status.json',dict(state='failed',errors=failed,logs=str(LOG)))
            raise RuntimeError(failed)
        jobs=ready()
        if not jobs:save(R/'queue_status.json',dict(state='complete'));return
        gpujobs=[j for j in jobs if j not in ('select1','select2','finish')]
        if not gpujobs and jobs[0] not in procs:
            j=jobs[0]
            with (LOG/(j+'.log')).open('a') as f:
                procs[j]=subprocess.Popen([sys.executable,'-um',M+'.queue','--job',j],env={**os.environ,'CUDA_VISIBLE_DEVICES':''},stdout=f,stderr=f)
        try:devices,free=inventory()
        except (OSError,subprocess.SubprocessError,ValueError) as e:
            save(R/'queue_status.json',dict(state='device_query_error',error=str(e)));time.sleep(30);continue
        for i,u,_,remaining in sorted(devices,key=lambda r:-int(r[3])):
            if u not in free:continue
            gpu=lock('device_'+u)
            if not gpu:continue
            slot=next((f for n in range(3) if (f:=lock('slot_'+str(n)))),None)
            if not slot:gpu.close();break
            lease=None
            for j in gpujobs:
                if (j not in procs and not done(j)
                    and int(remaining)>=memory_mib(j)+oom_extra.get(j,0)
                    and time.monotonic()>=retry_at.get(j,0)
                    and (lease:=lock('job_'+j))):break
            if lease:
                with (LOG/(j+'.log')).open('a') as f:
                    offsets[j]=f.tell()
                    print(time.ctime(),j,i,'free_MiB',remaining,'required_MiB',memory_mib(j)+oom_extra.get(j,0),flush=True)
                    handles=[gpu,slot,lease]
                    procs[j]=subprocess.Popen([sys.executable,'-um',M+'.queue','--job',j],env={**os.environ,'CUDA_VISIBLE_DEVICES':u},pass_fds=[h.fileno() for h in handles],stdout=f,stderr=f)
                lease.close()
            slot.close();gpu.close()
        save(R/'queue_status.json',dict(state='running' if procs else 'waiting_for_gpu_memory',ready=jobs,active={j:p.pid for j,p in procs.items()},device_columns=['index','uuid','utilization_pct','free_MiB'],device_snapshot=devices,eligible_devices=sorted(free),required_MiB={j:memory_mib(j)+oom_extra.get(j,0) for j in gpujobs},updated=time.time(),failures=failed))
        time.sleep(30)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--job');a=p.parse_args()
    if a.job:runjob(a.job)
    else:dispatch()
