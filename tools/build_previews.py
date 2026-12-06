"""Export deterministic, paired image previews from a full experiment checkout."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
from PIL import Image, ImageDraw

KINDS = ("explicit", "preserve", "implicit", "mixed")

def read(path, sep="\t"):
    with path.open() as f:
        return list(csv.DictReader(f, delimiter=sep))

def main(src):
    dst = Path("previews")
    dst.mkdir(exist_ok=True)
    index, groups = [], []
    def export(family, method, items):
        folder = dst / family / method
        folder.mkdir(parents=True, exist_ok=True)
        page = Image.new("RGB",(1120,130*((len(items)+9)//10)),"white")
        draw = ImageDraw.Draw(page)
        for j, (path,key,kind,prompt,split) in enumerate(items):
            target = folder/(key+".webp")
            with Image.open(src/path) as im:
                thumb=im.convert("RGB").resize((320,320),Image.Resampling.LANCZOS)
                thumb.save(target,quality=86,method=3)
                x,y=j%10*112,j//10*130
                page.paste(thumb.resize((108,108)),(x,y))
                draw.text((x,y+109),str(j+1),fill="black")
            index.append((family,method,j+1,kind,split,prompt,str(path),target.as_posix(),hashlib.sha256(target.read_bytes()).hexdigest()))
        page.save(folder/"contact.jpg",quality=84)
        links="\n".join(f"{i+1}. [{k} · {key}]({key}.webp)" for i,(_,key,k,_,_) in enumerate(items))
        (folder/"README.md").write_text(f"# {family} · {method}\n\n{len(items)} 张配对预览。序号对应下方原图索引。\n\n![编号总览](contact.jpg)\n\n"+links+"\n")
        groups.append((family,method,len(items)))
    for model in ("sd","flux"):
        root=Path("results/scale")/model
        rows=read(src/root/"per_image.tsv")
        # Three indices match the Excel gallery; choose one draw per template.
        tids=sorted(set([0,27,54]+[round(i*79/24) for i in range(25)]) )
        tids=[i for i in tids if i not in (26,53)][:25]
        assert len(tids)==25 and {0,27,54}<=set(tids)
        for m in sorted({r["method"] for r in rows}):
            selected=[]
            for k in KINDS:
                for i in tids:
                    draw=0 if i in (0,27,54) else (i*3)%10
                    r=next(r for r in rows if r["method"]==m and r["kind"]==k and int(r["template"])==i and int(r["draw"])==draw)
                    selected.append((root/r["path"],f"{k}-{i:02d}-{draw}",k,r["prompt"],"scale"))
            export(model,m,selected)
    root=Path("results/acceptance/visual")
    rows=read(src/root/"per_image.csv",",")
    for m in sorted({r["method"] for r in rows}):
        export("visual_sd",m,[(root/r["path"],f"d{r['depth']}-{r['input']}-{int(r['index']):02d}",r["input"],"",r["depth"]) for r in rows if r["method"]==m and int(r["index"])%3!=2])
    root=Path("results/acceptance/sd35")
    for p in sorted((src/root).glob("*/manifest.json")):
        rows=json.loads(p.read_text())
        export("sd35",p.parent.name,[(root/r["path"],f"{r['kind']}-{r['template']}-{r['seed']}",r["kind"],r["prompt"],"pilot") for r in rows])
    # Retain the early SD controls that have no counterpart in the full-scale table.
    methods={}
    for split in ["pilot","confirm"]:
        root=Path("results/extensions/sd_first")/split
        rows=read(src/root/"per_image.tsv")
        for m in sorted({r["method"] for r in rows} - {"adaptive","base","map","rank1","cal","cal_adaptive","map_adaptive","beta110"}):
            group=methods.setdefault(m,[])
            for k in KINDS:
                for r in [r for r in rows if r["method"]==m and r["kind"]==k][:12]:
                    group.append((root/r["path"],f"{split}-{k}-{r['template']}-{r['seed']}",k,r["prompt"],split))
    for m,rows in methods.items():export("sd_pilot",m,rows)
    with (dst/"manifest.tsv").open("w") as f:
        wr=csv.writer(f,delimiter="\t")
        wr.writerow(["family","method","number","kind","split_or_depth","prompt","original_path","preview_path","sha256"])
        wr.writerows(index)
    (dst/"README.md").write_text("# 配对预览索引\n\nSD 与 FLUX 全规模实验每种方法 100 张，四类各 25 张。同模型各方法使用完全相同的模板、批内序号。纯视觉每组 96 张，包含目标、诱饵和干净底图、两种反演深度。SD3.5 每组展示实际生成的全部 64 张。早期 SD 消融每个可用批次取 48 张。每组 README 含编号总览及单图链接，预览为 320px WebP。原始 PNG 的相对路径、提示与预览校验值见[索引](manifest.tsv)。\n\n|系列|方法|预览张数|\n|---|---|---:|\n"+"".join(f"|{f}|[{m}]({f}/{m}/README.md)|{n}|\n" for f,m,n in groups))
    print(len(groups),len(index))
if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("experiment_root",type=Path)
    main(p.parse_args().experiment_root)
