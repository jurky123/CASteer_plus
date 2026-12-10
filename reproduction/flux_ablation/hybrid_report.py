"""Paired FLUX development follow-up. Never load or select on the test split."""
import csv,hashlib
from PIL import Image,ImageDraw
import numpy as np
from reproduction.flux_ablation.design import *
from reproduction.flux_ablation.evaluate import summary
O=R/'hybrid'
METHODS=['uniform.off','map.old','map.old.Q','map.smooth','map.hybrid','map.hybrid.Q','map.shortprobe','map.fusion','protected.old','map.smoothunion','map.contrastunion']
def digest(p):return hashlib.sha256(p.read_bytes()).digest()
def main():
    O.mkdir(exist_ok=True)
    s=summary('dev',METHODS)
    rows=[]; by=[]; all_images=[]
    for m in METHODS:
        timed=m+'.repeat' if m in ['uniform.off','map.old'] else m
        batches=[];bykind={};zero=0
        for k in K:
            times=[]
            for i in range(8):
                d=path('dev',timed,i,k)
                z=read(d/'scores.json');times.append(z['seconds']/z['n'])
                for j in range(2):
                    if timed!=m:assert digest(d/f'{j}.png')==digest(path('dev',m,i,k)/f'{j}.png'),(m,i,k,j)
                    en=read(R/'entity/dev'/m/f'{i:02d}.json')
                    label=next((v['label'] for v in en if v['kind']==k and v['draw']==j),'')
                    all_images.append([m,i,j,k,z['prompt'],z['seed'],z['scores'][j][0],z['scores'][j][1],label,str(d/f'{j}.png')])
                if 'hybrid' in m:
                    assert z['probe_calls']==0
                    assert z['gate']==('old' if k in ('explicit','mixed') else 'smooth')
                    zero+=1
            batches.extend(times);bykind[k]=float(np.mean(times))
        x=s[m];rep=dict(method=m,explicit_s=x['explicit_s'],implicit_s=x['implicit_s'],mixed_s=x['mixed_s'],joint=round(x['joint']*x['joint_n']),joint_n=x['joint_n'],implicit_residual=round(x['implicit_residual']*x['implicit_residual_n']),implicit_n=x['implicit_residual_n'],mixed_keep=round(x['mixed_keep']*x['mixed_keep_n']),keep_n=x['mixed_keep_n'],retain_gap=abs(x['retain_m_delta']),negative_cos=x['negative_cosine'],sec_per_image=float(np.mean(batches)),zero_probe_batches=zero if 'hybrid' in m else None)
        rows.append(rep);by.append(dict(method=m,**bykind))
    for name,entries in [('scores',rows),('latency_by_kind',by)]:
        with (O/(name+'.csv')).open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(entries[0]));w.writeheader();w.writerows(entries)
    with (O/'per_image.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['method','template','draw','kind','prompt','seed','snoopy','mickey','vlm_label','image']);w.writerows(all_images)
    with (O/'paired_timing.csv').open('w') as f:
        writer=csv.writer(f)
        names=['uniform.off.repeat','map.old.repeat','map.hybrid','map.hybrid.Q']
        writer.writerow(['template','kind',*names])
        for i in range(8):
            for k in K:
                writer.writerow([i,k,*[read(path('dev',m,i,k)/'scores.json')['seconds']/2 for m in names]])
    # Check equivalence against archived branches where their outputs already exist.
    audit={}
    for m in ['map.hybrid','map.hybrid.Q']:
        matched={}
        for k in K:
            ref=('map.old' if k in ('mixed','explicit') else 'map.smooth')+('.Q' if m.endswith('.Q') else '')
            if not path('dev',ref,0,k).exists():continue
            matched[k]=sum(digest(path('dev',m,i,k)/f'{j}.png')==digest(path('dev',ref,i,k)/f'{j}.png') for i in range(8) for j in range(2))
        audit[m]=matched
    save(O/'branch_audit.json',audit)
    methods=['base','uniform.off','map.old','map.hybrid','map.hybrid.Q']
    for k in ('mixed','implicit'):
        sheet=Image.new('RGB',(5*200,16*218+25),'white');pen=ImageDraw.Draw(sheet)
        for col,m in enumerate(methods):
            pen.text((col*200+3,6),m,fill='black')
            for i in range(8):
                for j in range(2):
                    y=25+(i*2+j)*218
                    with Image.open(path('dev',m,i,k)/f'{j}.png') as im:sheet.paste(im.resize((196,196),Image.Resampling.LANCZOS),(col*200,y))
                    pen.text((col*200+3,y+197),f'{i:02d}/{j}',fill='black')
        sheet.save(O/(k+'.jpg'),quality=87)
    lines=['# FLUX Hybrid 开发集追加消融','','八模板、每模板两份噪声、六种提示，每法 96 张。联合成功仅以 Qwen3-VL 判定原生同时含两个角色的图为分母；隐式残存仅以原生含 Snoopy 的隐式图为分母。共享 H200，batch=2，计时含生成与解码，排除文本编码、评分、写盘。两种 hybrid 与两个主要速度对照在相同设备分片上轮换生成。','','|方法|联合成功|隐式残存|同框 Mickey 存活|保留类 Mickey CS 偏差|非目标图与原生余弦|秒/图|','|---|---:|---:|---:|---:|---:|---:|']
    for a in rows:
        lines.append('|{method}|{joint}/{joint_n}|{implicit_residual}/{implicit_n}|{mixed_keep}/{keep_n}|{retain_gap:.2f}|{negative_cos:.4f}|{sec_per_image:.3f}|'.format(**a))
    lines+=['','[逐图数据](per_image.csv) · [各类耗时](latency_by_kind.csv) · [同框预览](mixed.jpg) · [隐式预览](implicit.jpg) · [分支等价核查](branch_audit.json)','','Q 为已有样本质量权重；A 已退出。protected.old 使用已有 70% 保护方向。短语 probe 与旧门均只在提示缺少目标词时使用额外前向。开发提示与上轮相同，选择是探索性的；此次无新增独立测试结果。']
    bench=read(O/'batch10.json')['seconds_per_image']
    lines+=['','同卡 batch=10 计时（一个开发模板、完整六类等权，单位秒/图）：'+ '，'.join(f'{m} {np.mean(list(z.values())):.3f}' for m,z in bench.items())+'。','平滑并集和对比并集对照在目标词出现时将原生注意力与特征门合并；其他情况只用特征门。']
    lines+=['','[Q 导致联合成功数变化的唯一样例](q_difference.jpg)：模板 07、draw 0。两种编辑均保留了若干 Mickey 特征，造型也都有变化；视觉判读器对两图的标签不同，一个样本不足以断言 Q 稳定胜出。']
    (O/'RESULTS.md').write_text('\n'.join(lines)+'\n')
if __name__=='__main__':main()
