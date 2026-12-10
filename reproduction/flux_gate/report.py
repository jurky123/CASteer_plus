"""Export the fixed screen, raw scores, and same-noise review panels."""
import csv
import numpy as np
from PIL import Image, ImageDraw
from reproduction.flux_ablation.design import R, K, cases, path, read, save
from reproduction.flux_ablation.evaluate import summary
from reproduction.flux_gate.queue import OUT

def write_table(split,methods):
    values=summary(split,methods)
    fields=['method','implicit_s','negative_cosine','absolute_retain_m_delta','implicit_residual_count','implicit_n','joint_count','joint_n','absolute_mixed_m_delta','generated_images','reused_images','seconds_per_image']
    if split=='test':
        from reproduction.refine.metrics import exact_fid
        native=np.load(R/'fid_base.npy')
        fields.append('Mickey_FID')
    rows=[]
    with (OUT/f'{split}_images.csv').open('w') as stream:
        writer=csv.writer(stream,lineterminator='\n')
        writer.writerow(['method','template','kind','seed','draw','prompt','file','reused_hybrid_Q','batch_seconds','snoopy_clip','mickey_clip','gate','probe_calls'])
        for method in methods:
            s=values[method]
            count=reused=0
            candidate=method not in ('base','uniform.off','map.old','map.hybrid.Q')
            for i in range(8 if split=='dev' else 80):
                for k,p,seed,n in cases(split,i):
                    folder=path(split,method,i,k)
                    z=read(folder/'scores.json')
                    assert (z['prompt'],z['seed'],z['n'],len(z['scores']))==(p,seed,n,n)
                    shared=candidate and k in ('explicit','mixed')
                    if shared:
                        assert folder.resolve()==path(split,'map.hybrid.Q',i,k).resolve()
                        reused+=n
                    else:count+=n
                    if candidate:assert z['probe_calls']==0
                    for j,(a,b) in enumerate(z['scores']):
                        file=folder/f'{j}.png'
                        assert file.stat().st_size
                        writer.writerow([method,i,k,seed,j,p,file,shared,z['seconds'],a,b,z.get('gate'),z.get('probe_calls')])
            row=dict(method=method,implicit_s=s['implicit_s'],negative_cosine=s['negative_cosine'],absolute_retain_m_delta=abs(s['retain_m_delta']),implicit_n=s['implicit_residual_n'],implicit_residual_count=round(s['implicit_residual']*s['implicit_residual_n']),joint_n=s['joint_n'],joint_count=round(s['joint']*s['joint_n']),absolute_mixed_m_delta=abs(s['mixed_m_delta']),generated_images=count if candidate else 0,reused_images=reused if candidate else count,seconds_per_image=s['seconds_per_image'])
            if split=='test':
                row['Mickey_FID']=exact_fid(native,np.load(R/f'fid_{method}.npy'))
                s['Mickey_FID']=row['Mickey_FID']
            rows.append(row)
    save(OUT/f'{split}_metrics.json',values)
    with (OUT/f'{split}.csv').open('w') as stream:
        w=csv.DictWriter(stream,fieldnames=fields,lineterminator='\n')
        w.writeheader();w.writerows(rows)
    for kind in ('implicit','retain','hard','unrelated'):
        panel=Image.new('RGB',(160*len(methods),8*180+20),'white')
        pen=ImageDraw.Draw(panel)
        for col,m in enumerate(methods):
            pen.text((col*160,2),m,fill='black')
            for row in range(8):
                i=row if split=='dev' else row*10
                with Image.open(path(split,m,i,kind)/'0.png') as im:
                    panel.paste(im.resize((158,158)),(col*160,20+row*180))
                pen.text((col*160,178+row*180),f'{kind} {i:02}/0',fill='black')
        panel.save(OUT/f'{split}_{kind}.jpg',quality=90)
    return rows

if __name__=='__main__':
    sel=read(OUT/'selection.json')
    refs=['base','uniform.off','map.old','map.hybrid.Q']
    write_table('dev',refs+list(sel['results']))
    if sel['winner']:
        write_table('test',refs+[sel['winner']])
