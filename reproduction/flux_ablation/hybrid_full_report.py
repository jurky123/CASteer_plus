"""Validate the frozen test and export paired observations and comparisons."""
import csv
import numpy as np
from PIL import Image, ImageDraw
from reproduction.flux_ablation.hybrid_full import METHODS, OUT
from reproduction.flux_ablation.design import R, K, cases, path, read, save
from reproduction.flux_ablation.evaluate import summary
from reproduction.refine.metrics import exact_fid

def report():
    methods = ['base','uniform.off','map.old',*METHODS]
    values = summary('test', methods)
    native = np.load(R/'fid_base.npy')
    with (OUT/'images.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(['method','template','kind','prompt','batch_seed','draw','gate','batch_probe_calls','batch_seconds','snoopy_clip','mickey_clip','file'])
        for method in methods:
            feature = np.load(R/f'fid_{method}.npy')
            assert feature.shape == native.shape == (800,2048)
            values[method]['Mickey_FID'] = exact_fid(native,feature)
            for i in range(80):
                for kind,prompt,seed,n in cases('test',i):
                    folder=path('test',method,i,kind)
                    z=read(folder/'scores.json')
                    assert (z['prompt'],z['seed'],z['n'],len(z['scores']))==(prompt,seed,n,n)
                    assert len(list(folder.glob('*.png')))==n
                    if method in METHODS:
                        assert z['probe_calls']==0 and z['gate']==('old' if kind in ('explicit','mixed') else 'smooth')
                    for j,(s,m) in enumerate(z['scores']):
                        file=folder/f'{j}.png'
                        assert file.stat().st_size>0
                        writer.writerow([method,i,kind,prompt,seed,j,z.get('gate'),z.get('probe_calls'),z['seconds'],s,m,file])
    save(OUT/'summary.json',values)
    with (OUT/'summary.csv').open('w',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=['method',*values['base']])
        writer.writeheader()
        for method,v in values.items():
            writer.writerow(dict(method=method,**v))
    lines = [
        '# FLUX.1-schnell · Snoopy 擦除与 Mickey 保留',
        '',
        '两种 hybrid 配置在生成前冻结。每种配置 80 个测试模板 × 6 类提示 × 10 张，共 4,800 张。三个历史对照复用同一模板、种子、批大小和分辨率。历史对照结果在本轮前已知。',
        '',
        '|配置|显式 Snoopy ↓|隐式 Snoopy ↓|同框 Snoopy ↓|同框 Mickey 分数均值偏差绝对值 ↓|单独 Mickey FID ↓|非目标图像余弦 ↑|联合成功 ↑|隐式残存 ↓|秒/图 ↓|',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|',
    ]
    for method, v in values.items():
        row = [method, *[f"{v[k+'_s']:.2f}" for k in K[:3]],
               f"{abs(v['mixed_m_delta']):.2f}", f"{v['Mickey_FID']:.2f}", f"{v['negative_cosine']:.4f}"]
        for metric in ('joint','implicit_residual'):
            n = v[metric+'_n']
            row.append(f"{round(v[metric]*n)}/{n}" if n else '0/0')
        lines.append('|'+'|'.join(row+[f"{v['seconds_per_image']:.3f}"])+'|')
    lines.extend([
        '',
        'Snoopy 分数为图像与目标文本的 CLIP 相似度经截断和缩放后的值，每类 800 张。非目标余弦为难负例和无关提示共 1,600 张图与原生同噪声图的 CLIP 图像特征余弦。',
        '',
        'Mickey FID 将各方法的 800 张单独 Mickey 图与原生模型的对应 800 张比较。Qwen3-VL 在固定的 20 个模板上各取第 0 张、四种提示，共 80 张/法。联合成功的分母为原生同框可识别双角色的数量，分子为处理后仅识别到 Mickey 的数量。隐式残存的分母为原生可识别 Snoopy 的隐式图数。自动判读有误差。',
        '',
        '两种新方法均核对全部 480 批的提示、种子、门控分支与零辅助 Probe。计时覆盖 4 步生成和解码，以批耗时除以 10，不含文本编码、评价和文件写入。共享 GPU 负载及不同运行时段会影响速度比较。',
        '',
        '逐图 CLIP 与批计时见 images.csv，完整均值见 summary.csv，100 组同噪声对照见 paired100/。',
    ])
    (OUT/'RESULTS.md').write_text(chr(10).join(lines)+chr(10))
    for kind in K:
        panel=Image.new('RGB',(len(methods)*210,6*220+25),'white')
        pen=ImageDraw.Draw(panel)
        for col,method in enumerate(methods):
            pen.text((col*210,4),method,fill='black')
            for row,i in enumerate(range(0,72,12)):
                with Image.open(path('test',method,i,kind)/'0.png') as im:
                    panel.paste(im.resize((200,200)),(col*210,25+row*220))
                pen.text((col*210,225+row*220),f'{kind}  {i:02d}/0',fill='black')
        panel.save(OUT/f'{kind}.jpg',quality=90)

    # One paired draw from each of 100 cells spread over all six prompt groups.
    preview = OUT / 'paired100'
    preview.mkdir(exist_ok=True)
    import random
    picks = random.Random(1690000).sample(
        [(i,k,j) for i in range(80) for k in K for j in range(10)], 100)
    for page in range(10):
        panel=Image.new('RGB',(len(methods)*180,10*190+25),'white')
        pen=ImageDraw.Draw(panel)
        for col,method in enumerate(methods):
            pen.text((col*180,4),method,fill='black')
            for row,(i,k,j) in enumerate(picks[page*10:page*10+10]):
                with Image.open(path('test',method,i,k)/f'{j}.png') as im:
                    panel.paste(im.resize((174,174)),(col*180,25+row*190))
                pen.text((col*180,199+row*190),f'{k} {i:02d}/{j}',fill='black')
        panel.save(preview/f'{page+1:02d}.jpg',quality=90)
    save(preview/'index.json',picks)

if __name__=='__main__':
    report()
