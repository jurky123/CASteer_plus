"""Export paired representative previews of every verified method and shareable evidence."""
import csv,json,zipfile
from pathlib import Path
from PIL import Image,ImageDraw
import pandas as pd
from reproduction.refine.fit import ROOT
from reproduction.refine.trial import WORDS

def main():
    rows=[];summary=["# 多指标实验配对预览","","每种方法四类各 25 张，统一使用模板索引与批内序号。320 px 预览用于逐图对照；指标在原始 512 px 图像上计算。","","|模型|方法|100 张预览总览|","|---|---|---|"]
    for model,root in [("sd",ROOT/"confirm"),("flux",ROOT/"flux/confirm")]:
        methods=sorted(pd.read_csv(root/"all_fid.tsv",sep="\t").method.unique())
        for m in methods:
            folder=ROOT/"previews"/model/m;folder.mkdir(parents=True,exist_ok=True)
            grid=Image.new("RGB",(1200,1320),"white");pen=ImageDraw.Draw(grid)
            for c,k in enumerate(WORDS):
                for j in range(25):
                    template=round(j*79/24);draw=(3*j)%10
                    f=root/m/k/f"{template:02d}-{draw}.png"
                    if not f.exists():f=Path("results/scale")/model/m/k/f.name
                    dest=folder/f"{k}-{f.stem}.webp"
                    with Image.open(f) as im:
                        small=im.resize((320,320),Image.Resampling.LANCZOS);small.save(dest,quality=82)
                        n=c*25+j;x,y=n%10*120,n//10*132
                        grid.paste(small.resize((112,112)),(x,y));pen.text((x,y+112),f"{k[:3]} {template:02d}-{draw}",fill="black")
                    rows.append(dict(model=model,method=m,kind=k,template=template,draw=draw,preview=str(dest.relative_to(ROOT)),original=str(f)))
            grid.save(folder/"contact.jpg",quality=85)
            summary.append(f"|{model}|{m}|[查看]({model}/{m}/contact.jpg)|")
    (ROOT/"previews/README.md").write_text("\n".join(summary)+"\n")
    pd.DataFrame(rows).to_csv(ROOT/"previews/index.tsv",sep="\t",index=False)
    return len(rows)
if __name__=="__main__":print(main())
