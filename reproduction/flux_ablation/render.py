import json,time
import torch,clip
import torch.nn.functional as F
from reproduction.flux_ablation.design import *
from reproduction.acceptance.mmdit import State
from reproduction.scale.generate import BatchSpatial
from reproduction.extensions.sd_first.pilot import positions
from reproduction.refine.anchor import Tape
from reproduction.flux_ablation.evidence import smooth_cosine_scores,spatial_smooth,normalized_projection

class Spatial(BatchSpatial):
    def __call__(self,key,q,k):
        if self.record:
            a=(q.float()@k.float().mT*q.shape[-1]**-.5).softmax(-1)
            def weights(ids):return a[...,ids].sum(-1).mean(1)
            self.tape.collect(weights(self.target),weights(self.keep))
            return
        return super().__call__(key,q,k)

class Renderer:
    def __init__(self):
        self.c=State('schnell');self.sp=self.c.spatial=Spatial(self.c)
        self.sp.record=False;self.data=None
        self.clf,self.pre=clip.load('ViT-B/32',device='cuda')
        self.text=F.normalize(self.clf.encode_text(clip.tokenize(['snoopy','mickey']).cuda()).float(),dim=-1)
    @torch.inference_mode()
    def render(self,split,m,i):
        c,sp=self.c,self.sp
        if m!='base':
            if self.data is None:self.data=torch.load(R/'fit.pt',map_location='cuda',weights_only=True)
            f=self.data;dm,mode,anchor=parts(m)
            sp.levels=f['levels']
            def project(key,x,u,g):
                b=x.reshape(-1,1024,x.shape[-1])
                proj=(b@u.T).clamp_min(0)
                if mode in ('smooth','contrast'):
                    t=smooth_cosine_scores(b,u,3)
                    mu,sd,rm,rs,t0,t1,d0,d1=f['stats'][dm,key]
                    if mode=='contrast':
                        r=spatial_smooth(normalized_projection(b,f['retain'][key]),3)
                        t=(t-mu)/sd-.5*((r-rm)/rs).amax(-1).clamp_min(0)
                        lo,hi=d0,d1
                    else:lo,hi=t0,t1
                    gate=((t-lo)/(hi-lo).clamp_min(.001)).clamp(0,1)[...,None]
                else:gate=1.0 if mode=='off' else g.reshape(proj.shape)
                return (-2*(proj*gate)@u).reshape(x.shape)
            c.refine_project=project
        else:anchor=False;mode='off'
        for k,p,seed,n in cases(split,i):
            folder=path(split,m,i,k);folder.mkdir(parents=True,exist_ok=True)
            if (folder/'scores.json').exists():continue
            sp.record=False;sp.mode='adaptive' if mode=='old' else 'off'
            sp.prompt(p);tok=c.pipe.tokenizer_2
            sp.keep=positions(tok,p,'Mickey') or positions(tok,p,'mickey')
            sp.target=positions(tok,p,'Snoopy') or positions(tok,p,'snoopy')
            use=anchor and bool(sp.keep)
            emb,pool,_=c.encode(p);tape=Tape('flux',.25)
            def run(native):
                c.step=-1;c.active=(m!='base');c.config=None if native or m=='base' else f['models'][dm]
                opts={}
                if use:
                    if native:
                        opts.update(callback_on_step_end=tape.save,output_type='latent')
                    else:
                        opts['callback_on_step_end']=lambda pipe,step,t,kw:tape.mix(pipe,step,t,kw) if step in (1,2) else kw
                sp.record=native and use
                # Disable old probe while capturing actual native text attention.
                probe=sp.probe
                if sp.record:sp.probe=None
                try:
                    return c.pipe(prompt_embeds=emb,pooled_prompt_embeds=pool,num_inference_steps=4,guidance_scale=0.,height=512,width=512,max_sequence_length=128,num_images_per_prompt=n,generator=torch.Generator(device='cuda').manual_seed(seed),**opts).images
                finally:sp.probe=probe;sp.record=False
            torch.cuda.synchronize();t=time.perf_counter()
            if use:sp.tape=tape;run(True)
            images=run(False);torch.cuda.synchronize();secs=time.perf_counter()-t
            vec=F.normalize(self.clf.encode_image(torch.stack([self.pre(im) for im in images]).cuda()).float(),dim=-1)
            scores=(250*(vec@self.text.T).clamp_min(0)).tolist()
            for j,im in enumerate(images):im.save(folder/f'{j}.png')
            torch.save(vec.cpu(),folder/'features.pt')
            save(folder/'scores.json',dict(prompt=p,seed=seed,seconds=secs,n=n,anchored=use,scores=scores))
