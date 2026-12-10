import re,time
import torch,clip
import torch.nn.functional as F
from reproduction.flux_ablation.design import *
from reproduction.acceptance.mmdit import State
from reproduction.scale.generate import BatchSpatial
from reproduction.extensions.sd_first.pilot import positions
from reproduction.refine.trial import edit_gate
from reproduction.flux_ablation.evidence import smooth_cosine_scores,spatial_smooth,normalized_projection

def explicit_target_ids(tokenizer,prompt):
    spans=[m.span() for m in re.finditer(r'(?<!\w)snoopy(?!\w)',prompt,flags=re.IGNORECASE)]
    if not spans:return []
    offsets=tokenizer(prompt,truncation=True,max_length=128,return_offsets_mapping=True).offset_mapping
    return [i for i,(start,end) in enumerate(offsets)
            if any(start<b and end>a for a,b in spans)]

class Spatial(BatchSpatial):
    def before(self,module,args,kwargs):
        if self.probe is not None and self.mode!='off':self.probe_calls+=1
        super().before(module,args,kwargs)

class Renderer:
    def __init__(self):
        self.c=State('schnell');self.sp=self.c.spatial=Spatial(self.c)
        self.data=None;self.legacy=None
        self.clf,self.pre=clip.load('ViT-B/32',device='cuda')
        self.text=F.normalize(self.clf.encode_text(clip.tokenize(['snoopy','mickey']).cuda()).float(),dim=-1)
    @torch.inference_mode()
    def render(self,split,m,i,*,benchmark_kind=None):
        c,sp=self.c,self.sp
        if m!='base':
            if self.data is None:self.data=torch.load(R/'fit.pt',map_location='cuda',weights_only=True)
            f=self.data;dm,requested=parts(m)
            if dm=='protected' or requested=='fusion':
                if self.legacy is None:self.legacy=torch.load('results/refine/flux/fit.pt',map_location='cuda',weights_only=True)
            sp.levels=f['levels']
            def project(key,x,u,g):
                b=x.reshape(-1,1024,x.shape[-1])
                proj=(b@u.T).clamp_min(0)
                if mode in ('smooth','contrast','smoothunion','contrastunion'):
                    t=smooth_cosine_scores(b,u,3)
                    mu,sd,rm,rs,t0,t1,d0,d1=f['stats'][dm,key]
                    if mode in ('contrast','contrastunion'):
                        r=spatial_smooth(normalized_projection(b,f['retain'][key]),3)
                        t=(t-mu)/sd-.5*((r-rm)/rs).amax(-1).clamp_min(0)
                        lo,hi=d0,d1
                    else:lo,hi=t0,t1
                    gate=((t-lo)/(hi-lo).clamp_min(.001)).clamp(0,1)[...,None]
                    if mode.endswith('union') and g is not None:
                        gate=1-(1-g.reshape(proj.shape))*(1-gate)
                elif mode=='fusion':
                    gate,_=edit_gate('fusion',b,u,g.reshape(proj.shape),self.legacy['stats']['map'][key],key[0],4,key[1],0)
                else:gate=1.0 if mode=='off' else g.reshape(proj.shape)
                return (-2*(proj*gate)@u).reshape(x.shape)
            c.refine_project=project
        else:requested='off'
        for k,p,seed,n in cases(split,i):
            if benchmark_kind is not None:
                if k!=benchmark_kind:continue
                n=10
            else:
                folder=path(split,m,i,k);folder.mkdir(parents=True,exist_ok=True)
                if (folder/'scores.json').exists():continue
            target=explicit_target_ids(c.pipe.tokenizer_2,p)
            mode=('old' if target else 'smooth') if requested=='hybrid' else requested
            sp.mode='adaptive' if mode in ('old','shortprobe','fusion') or (mode.endswith('union') and target) else 'off'
            sp.probe_calls=0
            if requested=='hybrid' or mode.endswith('union'):
                sp.ids=target;sp.probe=None
            elif mode=='shortprobe' and not target:
                sp.ids=positions(c.pipe.tokenizer_2,'snoopy','snoopy');sp.probe=c.encode('snoopy')
            else:sp.prompt(p)
            emb,pool,_=c.encode(p)
            c.step=-1;c.active=m!='base'
            c.config=(self.legacy['models']['map_protected'] if dm=='protected' else f['models'][dm]) if c.active else None
            torch.cuda.synchronize();t=time.perf_counter()
            images=c.pipe(prompt_embeds=emb,pooled_prompt_embeds=pool,num_inference_steps=4,guidance_scale=0.,height=512,width=512,max_sequence_length=128,num_images_per_prompt=n,generator=torch.Generator(device='cuda').manual_seed(seed)).images
            torch.cuda.synchronize();secs=time.perf_counter()-t
            if requested=='hybrid' or mode.endswith('union'):assert sp.probe_calls==0
            if benchmark_kind is not None:return secs/n
            vec=F.normalize(self.clf.encode_image(torch.stack([self.pre(im) for im in images]).cuda()).float(),dim=-1)
            scores=(250*(vec@self.text.T).clamp_min(0)).tolist()
            for j,im in enumerate(images):im.save(folder/f'{j}.png')
            torch.save(vec.cpu(),folder/'features.pt')
            save(folder/'scores.json',dict(prompt=p,seed=seed,seconds=secs,n=n,gate=mode,probe_calls=sp.probe_calls,scores=scores))
