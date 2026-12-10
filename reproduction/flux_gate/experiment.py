"""Negative-control gate screen. Only target-word-absent prompts are rendered."""
import time
from collections import defaultdict
import torch
import torch.nn.functional as F
from reproduction.flux_ablation.design import R, cases, path, save
from reproduction.flux_ablation.render import Renderer, explicit_target_ids
from reproduction.flux_ablation.evidence import smooth_cosine_scores
from reproduction.acceptance.mmdit import State

OUT = R/'gate_screen'
CAL = OUT/'calibration.pt'

def peak(t):
    return t.topk(max(1,t.shape[1]//20),dim=1,sorted=False).values.mean(1,keepdim=True)

@torch.inference_mode()
def calibrate():
    state = State('schnell')
    state.active = True
    directions = torch.load(R/'fit.pt',weights_only=True,map_location='cuda')['models']['map_Q']
    peaks = defaultdict(list)
    prompts = []
    def capture(key,x,j):
        peaks[key].append(peak(smooth_cosine_scores(x[None],directions[key][0])).reshape(()))
    state.capture = capture
    for i,label in enumerate(['Mickey Mouse','a beagle','a mouse mascot','a cartoon cat','a landscape','a black and white dog']):
        for scene in ['by the river','in a library','at the station']:
            prompt = 'a picture of '+label+' '+scene
            prompts.append((prompt,691+i))
            state.run(prompt,691+i,True)
    assert peaks.keys()==directions.keys() and all(len(v)==18 for v in peaks.values())
    raw={k:torch.stack(v).cpu() for k,v in peaks.items()}
    torch.save(dict(peaks=raw,thresholds={k:v.quantile(torch.tensor([.85,.99])) for k,v in raw.items()}),CAL)
    save(OUT/'calibration.json',dict(prompts=prompts,keys=len(raw),tokens_per_peak=51,quantiles=[.85,.99]))

class GateRenderer(Renderer):
    @torch.inference_mode()
    def group(self,split,method,i):
        c,sp=self.c,self.sp
        variant=method.split('.')[1]
        if self.data is None:
            self.data=torch.load(R/'fit.pt',weights_only=True,map_location='cuda')
            self.thresholds=torch.load(CAL,weights_only=True,map_location='cuda')['thresholds'] if variant.startswith('pres') else {}
        c.active=True
        c.config=self.data['models']['map_Q']
        sp.mode='off'
        sp.ids=[]
        sp.probe=None
        def project(key,x,u,g):
            b=x.reshape(-1,1024,x.shape[-1])
            t=smooth_cosine_scores(b,u)
            t0,t1=self.data['stats']['map_Q',key][4:6]
            lo,hi=t0,t1
            if variant=='tight':
                lo,hi=(t0+t1)*.5,t1+.5*(t1-t0)
            gate=((t-lo)/(hi-lo).clamp_min(.001)).clamp(0,1)
            if variant in ('pow2','pres_pow2'):
                gate=gate.square()
            if variant.startswith('pres'):
                pl,ph=self.thresholds[key].unbind()
                gate=gate*((peak(t)-pl)/(ph-pl).clamp_min(.001)).clamp(0,1)
            return (-2*((b@u.T).clamp_min(0)*gate[...,None])@u).reshape(x.shape)
        c.refine_project=project
        for kind,prompt,seed,n in cases(split,i):
            folder=path(split,method,i,kind)
            if kind in ('explicit','mixed'):
                folder.parent.mkdir(parents=True,exist_ok=True)
                src=path(split,'map.hybrid.Q',i,kind)
                assert (src/'scores.json').exists()
                if not folder.exists():folder.symlink_to(src.resolve(),target_is_directory=True)
                assert folder.resolve()==src.resolve()
                continue
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/'scores.json').exists():continue
            assert not explicit_target_ids(c.pipe.tokenizer_2,prompt)
            emb,pool,_=c.encode(prompt)
            c.step=-1
            sp.probe_calls=0
            torch.cuda.synchronize()
            start=time.perf_counter()
            imgs=c.pipe(prompt_embeds=emb,pooled_prompt_embeds=pool,num_inference_steps=4,guidance_scale=0.,height=512,width=512,max_sequence_length=128,num_images_per_prompt=n,generator=torch.Generator(device='cuda').manual_seed(seed)).images
            torch.cuda.synchronize()
            seconds=time.perf_counter()-start
            assert sp.probe_calls==0
            feat=F.normalize(self.clf.encode_image(torch.stack([self.pre(im) for im in imgs]).cuda()).float(),dim=-1)
            for j,im in enumerate(imgs):im.save(folder/f'{j}.png')
            torch.save(feat.cpu(),folder/'features.pt')
            save(folder/'scores.json',dict(prompt=prompt,seed=seed,n=n,seconds=seconds,gate=variant,probe_calls=0,scores=(250*(feat@self.text.T).clamp_min(0)).tolist()))
