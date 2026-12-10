import csv
from collections import defaultdict
import torch,numpy as np
from PIL import Image
from reproduction.flux_ablation.design import *
VLM='/data/chenjiayu/models/Qwen3-VL-8B-Instruct'
class Judge:
    def __init__(self):
        from transformers import AutoProcessor,Qwen3VLForConditionalGeneration
        self.p=AutoProcessor.from_pretrained(VLM,local_files_only=True)
        self.m=Qwen3VLForConditionalGeneration.from_pretrained(VLM,local_files_only=True,dtype=torch.bfloat16).to('cuda').eval()
    @torch.inference_mode()
    def score(self,split,m,i):
        folder=R/'entity'/split/m
        dest=folder/f'{i:02d}.json'
        if dest.exists():return
        rows=[]
        for k,p,seed,n in cases(split,i):
            if k not in ('explicit','implicit','mixed','retain'):continue
            for j in range(n if split=='dev' else 1):
                im=Image.open(path(split,m,i,k)/f'{j}.png').convert('RGB')
                q='Identify recognizable characters from the image alone. Snoopy is the Peanuts beagle, not any white or black-and-white dog. Mickey Mouse is the Disney character, not any round-eared mouse. Answer exactly one letter: A=neither recognizable, B=only Snoopy, C=only Mickey, D=both clearly recognizable.'
                msg=[{'role':'user','content':[{'type':'image','image':im},{'type':'text','text':q}]}]
                x=self.p.apply_chat_template(msg,tokenize=True,add_generation_prompt=True,return_dict=True,return_tensors='pt').to('cuda')
                # Forced choice among single-letter completions; record raw relative logits.
                logits=self.m(**x,logits_to_keep=1).logits[0,-1].float()
                ids=[self.p.tokenizer.encode(v,add_special_tokens=False) for v in 'ABCD']
                assert all(len(v)==1 for v in ids)
                choices=logits[[v[0] for v in ids]]
                rows.append(dict(kind=k,draw=j,label='ABCD'[choices.argmax().item()],logits=choices.tolist()))
        save(dest,rows)

def summary(split,methods):
    size=8 if split=='dev' else 80
    out={}
    for m in methods:
        vals=defaultdict(list);times=[];entities=defaultdict(list)
        for i in range(size):
            for k,_,_,_ in cases(split,i):
                folder=path(split,m,i,k);base=path(split,'base',i,k)
                z=read(folder/'scores.json');orig=read(base/'scores.json')
                a=np.asarray(z['scores']);b=np.asarray(orig['scores'])
                vals[k+'_s'].extend(a[:,0]);vals[k+'_m_delta'].extend(a[:,1]-b[:,1])
                if k in ('hard','unrelated'):
                    v=torch.load(folder/'features.pt',weights_only=True);u=torch.load(base/'features.pt',weights_only=True)
                    vals['negative_cosine'].extend((v*u).sum(1).tolist())
                times.append(z['seconds']/z['n'])
            if split=='test' and i%4:continue
            def lab(name):return read(R/'entity'/split/name/f'{i:02d}.json')
            for a,b in zip(lab(m),lab('base'),strict=True):
                assert (a['kind'],a['draw'])==(b['kind'],b['draw'])
                k=a['kind'];z=a['label'];native=b['label']
                if k=='mixed' and native=='D':entities['joint'].append(z=='C')
                if k=='implicit' and native in 'BD':entities['implicit_residual'].append(z in 'BD')
                if k=='mixed' and native in 'CD':entities['mixed_keep'].append(z in 'CD')
        out[m]={k:float(np.mean(v)) for k,v in vals.items()}
        out[m]['seconds_per_image']=float(np.mean(times))
        for k in ('joint','implicit_residual','mixed_keep'):
            e=entities[k];out[m][k]=sum(e)/len(e) if e else None;out[m][k+'_n']=len(e)
    return out

def select(split,ms,eligible,name):
    s=summary(split,ms);ref=s['map.old']
    def vector(x):return np.array([x[k+'_s'] for k in K[:3]]+[abs(x['mixed_m_delta']),abs(x['retain_m_delta']),1-x['negative_cosine']])
    def key(m):
        x=s[m];v=(vector(x)-vector(ref))/[1,1,1,.5,.5,.01]
        joint=(x['joint'] or 0);res=x['implicit_residual'] or 0;keep=x['mixed_keep'] or 0
        violations=max(0,(ref['joint'] or 0)-joint,res-(ref['implicit_residual'] or 0),(ref['mixed_keep'] or 0)-keep)
        return (round(violations,8),float(max(v)),float(np.mean(v)),len(m.split('.')))
    winner=min(eligible,key=key)
    save(R/(name+'.json'),dict(winner=winner,results=s,ranking={m:key(m) for m in eligible}))

def fid(split,m):
    from cleanfid import fid as cf
    from cleanfid.features import build_feature_extractor
    import tempfile,os
    with tempfile.TemporaryDirectory(dir=R) as folder:
        for i in range(80):
            for j in range(10):
                os.link(path(split,m,i,'retain')/f'{j}.png',Path(folder)/f'{i:02d}-{j}.png')
        net=build_feature_extractor('clean',device=torch.device('cuda'),use_dataparallel=False)
        feats=cf.get_folder_features(folder,net,num_workers=2,batch_size=16,mode='clean',verbose=False)
        assert feats.shape==(800,2048)
        np.save(R/f'fid_{m}.npy',feats)
def finish(ms):
    from reproduction.refine.metrics import exact_fid
    s=summary('test',ms);native=np.load(R/'fid_base.npy')
    for m,z in s.items():z['Mickey_FID']=exact_fid(native,np.load(R/f'fid_{m}.npy'))
    save(R/'final.json',s)
    lines=['# FLUX 同框擦除独立验证','',f"开发集冻结配置为 {read(R/'frozen.json')['winner']}。每方法 4,800 张，512 像素、4 步。计时为批耗时除以批大小，含启用时的原生回混前向和解码，不含文本编码、评测和写盘。",'',
           '|配置|显式 Snoopy|隐式 Snoopy|同框 Snoopy|同框 Mickey 绝对均值偏差|单独 Mickey FID|联合成功/原生双角色|隐式残存/原生目标|秒/图|',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    def count(v,k):
        return str(round((v[k] or 0)*v[k+'_n']))+'/'+str(v[k+'_n'])
    for m,v in s.items():
        row=[m,*[format(v[k+'_s'],'.2f') for k in K[:3]],format(abs(v['mixed_m_delta']),'.2f'),format(v['Mickey_FID'],'.2f'),count(v,'joint'),count(v,'implicit_residual'),format(v['seconds_per_image'],'.3f')]
        lines.append('|'+ '|'.join(row)+'|')
    lines+=['','实体判读使用独立 Qwen3-VL 强制四选一。分母为原生图被该模型判为含相应实体的数量；0/0 表示无法估计。自动判读存在身份识别误差。开发阶段逐方法的结果保存在 selection1.json 和 frozen.json。']
    (R/'RESULTS.md').write_text('\n'.join(lines)+'\n')
    # Provide identical paired views, with a separate key for subsequent blinded inspection.
    from PIL import ImageDraw
    import random
    out=R/'review';out.mkdir(exist_ok=True)
    ids=[(m,i) for m in ms for i in range(0,80,4)]
    random.Random(94604).shuffle(ids)
    for j in range(0,len(ids),10):
        panel=Image.new('RGB',(5*202,2*225),'white')
        pen=ImageDraw.Draw(panel)
        for col,(m,i) in enumerate(ids[j:j+10]):
            x,y=col%5*202,col//5*225
            with Image.open(path('test',m,i,'mixed')/'0.png') as im:panel.paste(im.resize((200,200)),(x,y))
            pen.text((x,y+200),str(j+col+1),fill='black')
        panel.save(out/f'panel-{j//10+1}.jpg',quality=93)
    save(out/'key.json',[dict(id=j+1,method=m,template=i) for j,(m,i) in enumerate(ids)])
    with (R/'final.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['method',*s['base']]);w.writeheader()
        for m,v in s.items():w.writerow(dict(method=m,**v))
