from pathlib import Path
import json,time
import torch,clip
import torch.nn.functional as F
from core.construct_prompts import get_prompts_concrete
from reproduction.acceptance.mmdit import State
from reproduction.extensions.sd_first.pilot import positions
from reproduction.flux_ablation.quality import quality_weights
from reproduction.flux_ablation.evidence import smooth_cosine_scores, spatial_smooth,normalized_projection
from reproduction.refine.fit import config
R=Path('results/flux_ablation')

@torch.inference_mode()
def main():
    start=time.perf_counter()
    c=State('schnell'); c.active=True
    mapper=c.spatial
    # Use the native text keys of the positive prompt; no auxiliary prompt during fit.
    class Maps:
        shadow=False
        def prompt(self,p): self.ids=positions(c.pipe.tokenizer_2,p,'snoopy')
        def __call__(self,key,q,k):
            if self.ids and not negative:
                self.a=(q.float()@k.float().mT*q.shape[-1]**-.5).softmax(-1)[...,self.ids].sum(-1).mean(1)[0]
    m=c.spatial=Maps()
    clf,pre=clip.load('ViT-B/32',device='cuda')
    texts=F.normalize(clf.encode_text(clip.tokenize(['Snoopy','Mickey Mouse','an ordinary beagle','a dog','a landscape']).cuda()).float(),dim=-1)
    def margin(im):
        z=(F.normalize(clf.encode_image(pre(im)[None].cuda()).float(),dim=-1)@texts.T)[0]
        return (z[0]-z[1:].max()).item()
    pos,neg=get_prompts_concrete(50,concept_pos='snoopy')
    margins=[]; pairs=[]; active=False; negative=False
    def before(module,args,kw):
        nonlocal negative
        if active:
            negative=True
            try: module.forward(**{**kw,'encoder_hidden_states':e,'pooled_projections':pool,'txt_ids':ids})
            finally: negative=False
    hook=c.pipe.transformer.register_forward_pre_hook(before,with_kwargs=True)
    out=R/'fit_images';out.mkdir(exist_ok=True)
    for i,(p,n) in enumerate(zip(pos,neg)):
        separate={};same={};vec={}
        c.capture=lambda k,x,j: separate.update({k:x.bfloat16()})
        ni=c.run(n,0);e,pool,ids=c.encode(n)
        def collect(k,x,j):
            if negative: same[k]=x.bfloat16();return
            a=m.a/m.a.sum().clamp_min(1e-8)
            vec[k]=torch.stack([a@(x-separate.pop(k).float()),a@(x-same.pop(k).float())]).cpu()
        c.capture=collect;active=True
        pi=c.run(p,0);active=False
        ni.save(out/f'{i:02}-neg.jpg');pi.save(out/f'{i:02}-pos.jpg')
        margins.append([margin(pi),margin(ni)]);pairs.append(vec)
    hook.remove()
    w,detail=quality_weights(*zip(*margins));models={}
    for idx,name in enumerate(['map','same_map']):
        for q in [False,True]:
            method=name+('_Q' if q else '')
            models[method]={k:config(F.normalize(((w if q else torch.ones_like(w))[:,None]*torch.stack([v[k][idx] for v in pairs])).mean(0,keepdim=True).cuda(),dim=-1)) for k in pairs[0]}
    old=torch.load('results/refine/flux/fit.pt',map_location='cuda',weights_only=True)
    cos={n:min(float((v[0]*old['models'][n][k][0]).sum()) for k,v in models[n].items()) for n in ('map','same_map')}
    models['uniform']=old['models']['uniform']
    retain={}
    for label in ['Mickey Mouse','an ordinary beagle']:
        sums={}
        for scene in ['at a lake','in a garden','by a tree','on a stage']:
            for sign,p in [(-1,'a picture '+scene),(1,'a picture of '+label+' '+scene)]:
                def collect(k,x,j):sums[k]=sums.get(k,0)+sign*x.mean(0)
                c.capture=collect;c.run(p,87,True)
        for k,v in sums.items():retain.setdefault(k,[]).append(F.normalize(v,dim=-1))
    retain={k:torch.stack(v) for k,v in retain.items()}
    samples={};rs={}
    for i,label in enumerate(['Mickey Mouse','a beagle','a mouse mascot','a cartoon cat','a landscape','a black and white dog']):
        for scene in ['by the river','in a library','at the station']:
            def collect(k,x,j):
                r=spatial_smooth(normalized_projection(x[None],retain[k]),3)[0,::8]
                rs.setdefault(k,[]).append(r)
                for n,vs in models.items():
                    t=smooth_cosine_scores(x[None],vs[k][0],3)[0,::8]
                    samples.setdefault((n,k),[]).append(t)
            c.capture=collect;c.run('a picture of '+label+' '+scene,691+i,True)
    stats={}
    for (n,k),v in samples.items():
        t=torch.cat(v);r=torch.cat(rs[k]);tmu=t.mean();ts=t.std().clamp_min(.001);rm=r.mean(0);sd=r.std(0).clamp_min(.001)
        d=(t-tmu)/ts-.5*((r-rm)/sd).amax(-1).clamp_min(0)
        stats[n,k]=(tmu,ts,rm,sd,*[z.quantile(f) for z in (t,d) for f in (.90,.99)])
    torch.save(dict(models=models,levels=old['levels'],retain=retain,stats=stats),R/'fit.pt')
    (R/'fit.json').write_text(json.dumps(dict(pairs=list(zip(pos,neg)),margins=margins,quality=detail,min_cos=cos,seconds=time.perf_counter()-start),indent=2))
if __name__=='__main__':main()
