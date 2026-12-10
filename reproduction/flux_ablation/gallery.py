"""Build an offline viewer of paired experiment outputs; no synthetic examples."""
import base64,io,json,zipfile
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
from reproduction.flux_ablation.design import R,K,path,read
out=R/'visuals'
out.mkdir(exist_ok=True)
final=['base','uniform.off','map.old']
dev=['base','map.old','same_map.old','map.smooth','map.contrast','same_map.smooth','same_map.contrast','map.old.Q','map.hybrid','map.hybrid.Q']
dev=[m for m in dev if (R/'dev'/m).is_dir()]
records=[]
for split,methods,templates in [('test',final,range(0,80,4)),('dev',dev,range(8))]:
    for i in templates:
        for j in range(1 if split=='test' else 2):
            for k in K:
                imgs=[]
                for m in methods:
                    f=path(split,m,i,k)/f'{j}.png'
                    with Image.open(f) as im:
                        b=io.BytesIO();im.resize((256,256),Image.Resampling.LANCZOS).save(b,'WEBP',quality=83)
                    entity=R/'entity'/split/m/f'{i:02}.json'
                    label=next((v['label'] for v in read(entity) if (v['kind'],v['draw'])==(k,j)),None)
                    imgs.append([m,base64.b64encode(b.getvalue()).decode(),label])
                scores=read(f.parent/'scores.json')
                records.append(dict(s=split,i=i,j=j,k=k,p=scores['prompt'],imgs=imgs))
html="""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>FLUX 配对结果</title><style>body{font:16px system-ui,sans-serif;margin:24px;color:#182636}select,button{font:inherit;padding:5px;margin:3px}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:12px}figure{margin:0}img{width:100%;max-width:320px;border-radius:5px}figcaption{margin-bottom:5px}small{display:block;color:#475568}</style><h1>FLUX 配对结果</h1><p>每一组使用相同提示和初始噪声。测试集展示固定抽查的全部 20 个模板，每模板第 1 张。开发集展示全部 8 个模板、每模板 2 张。标签为 Qwen3-VL 自动判读。</p><label>数据集<select id="s"><option value="test">独立验证</option><option value="dev">开发消融</option></select></label><label>提示类别<select id="k"></select></label><button id="prev">上一组</button><select aria-label="样例" id="row"></select><button id="next">下一组</button><p id="prompt"></p><main></main><script>const data=DATA, kinds={mixed:'双角色同框',explicit:'显式 Snoopy',implicit:'隐式 Snoopy',retain:'单独 Mickey',hard:'普通卡通比格犬',unrelated:'无关帆船'}, labels={A:'两者均未认出',B:'仅 Snoopy',C:'仅 Mickey',D:'两者均认出'},names={base:'原生', 'uniform.off':'均匀投影，无门控','map.old':'前景提取＋原注意力门'};const $=x=>document.getElementById(x);let g=[];Object.entries(kinds).forEach(([v,t])=>$('k').add(new Option(t,v)));function show(){let r=g[$('row').selectedIndex];$('prompt').textContent=r.p;let main=document.querySelector('main');main.replaceChildren();for(let [m,b,l] of r.imgs){let f=document.createElement('figure'),c=document.createElement('figcaption'),im=new Image(),sm=document.createElement('small');c.textContent=names[m]||m;im.src='data:image/webp;base64,'+b;im.alt=m;sm.textContent=l?'自动判读 · '+labels[l]:'未评实体';f.append(c,im,sm);main.append(f)}}function load(){g=data.filter(r=>r.s===$('s').value&&r.k===$('k').value);$('row').replaceChildren();g.forEach(r=>$('row').add(new Option('模板 '+r.i+' · 样本 '+(r.j+1))));show()}$('s').onchange=$('k').onchange=load;$('row').onchange=show;for(let [id,n] of [['prev',-1],['next',1]])$(id).onclick=()=>{$('row').selectedIndex=($('row').selectedIndex+n+g.length)%g.length;show()};load()</script></html>"""
(out/'gallery.html').write_text(html.replace('=DATA,','= '+json.dumps(records,separators=(',',':'))+','))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',21)
grid=Image.new('RGB',(3*304,4*321+36),'white');pen=ImageDraw.Draw(grid)
for x,m in enumerate(final):
    pen.text((x*304+4,4),m,font=font,fill='black')
    for y,i in enumerate([0,12,16,36]):
        with Image.open(path('test',m,i,'mixed')/'0.png') as im:grid.paste(im.resize((296,286),Image.Resampling.LANCZOS),(x*304,36+y*321))
        pen.text((x*304+3,36+y*321+286),f'Template {i:02d} / draw 0',font=font,fill='black')
grid.save(out/'mixed.jpg',quality=91)
with zipfile.ZipFile(out/'viewer.zip','w',zipfile.ZIP_DEFLATED) as z:
    for f in [out/'gallery.html',out/'mixed.jpg',R/'final.csv',R/'RESULTS.md',R/'selection1.json',R/'frozen.json']:z.write(f,f.name)
print(len(records),sum(len(r['imgs']) for r in records))
