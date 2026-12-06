"""Export audited numeric tables for the refinement round to a single workbook."""
import csv,json,sys,zipfile
from pathlib import Path
from openpyxl import Workbook,load_workbook
from openpyxl.styles import Font,PatternFill,Alignment
from openpyxl.utils import get_column_letter

R=Path("results/refine")
def read(p):
    with p.open() as f:return list(csv.DictReader(f,delimiter="\t"))
def cast(x):
    if x in ("","None") or x is None:return None
    try:return float(x)
    except (TypeError,ValueError):return x
def main():
    w=Workbook();w.remove(w.active)
    def sheet(name,heads,rows,widths):
        s=w.create_sheet(name);s.append(heads)
        for r in rows:s.append([cast(x) for x in r])
        for c in s[1]:c.font=Font(color="FFFFFF",bold=True);c.fill=PatternFill("solid",fgColor="195568")
        for i,v in enumerate(widths,1):s.column_dimensions[get_column_letter(i)].width=v
        for row in list(s.rows)[1:]:
            for c in row:
                if c.row%2==0:c.fill=PatternFill("solid",fgColor="EAFAF7")
                if isinstance(c.value,float):c.number_format="0.00"
                c.alignment=Alignment(vertical="center",wrap_text=True)
        s.freeze_panes="C2";s.auto_filter.ref=s.dimensions;s.sheet_view.showGridLines=False
        return s
    notes=[
        ["成功标准","在同模型下，显式、隐式、同框 Snoopy CS 均降低；同框及单独 Mickey 平均 CS 与原生的距离均缩小；单独 Mickey 的 clean-FID 降低。六项点估计全部改善与六项均达到统计显著分开判断。"],
        ["规模","SD 与 FLUX 全规模每方法每类 800；筛选 48；额外保留每类 800；未见表述与冲突提示为补充压力测试。每批使用相同初始噪声进行配对。"],
        ["主对照","map_adaptive 是上一轮‘前景加权方向＋推理空间软门’。单项还报告相对 uniform 原方法与 adaptive 仅门控的差。"],
        ["误差区间","CS 按模板做成对 bootstrap。FID 配对删除组 jackknife 为近似区间。未校正多重比较。"],
        ["两类方法","图像内部方法不读取提示类别标签；intent、guard、anchor 额外使用披露的目标别名及具名 Mickey 保留先验。对照其泛化测试单独解释。"],
        ["时延","生成时间含共享 GPU 上的同步生成及解码，不含写盘。部分原图按先前完全等价条件复用。原生轨迹回混在触发时需要额外前向。"]]
    s=sheet("阅读说明",["项目","说明"],notes,[20,110])
    for i in range(2,len(notes)+2):s.row_dimensions[i].height=46
    for model in ["sd","flux"]:
        root=(R if model=="sd" else R/"flux")/"confirm"
        s=read(root/"all_fid.tsv")
        ix={(v["method"],v["kind"]):v for v in s}
        methods=sorted(set(a for a,b in ix))
        rows=[]
        for m in methods:
            vals=[ix[m,k][a] for k,a in [("explicit","snoopy"),("implicit","snoopy"),("mixed","snoopy"),("mixed","mickey"),("preserve","mickey"),("preserve","fid"),("explicit","batch_seconds"),("implicit","batch_seconds")]]
            rows.append([m,*vals])
        sheet(model+"全规模",["方法","显式 Snoopy↓","隐式 Snoopy↓","同框 Snoopy↓","同框 Mickey","单独 Mickey","Mickey FID↓","显式 秒/批","隐式 秒/批"],rows,[30]+[19]*8)
    for name,path in [("六指标差","all_objectives.tsv"),("四类耗时","timing.tsv"),("候选人区间","candidate_intervals.tsv"),("真实强度搜索","strength_search.tsv"),("定位诊断","localization_stages.tsv"),("阶段干预能量","energy_stages.tsv"),("隐式同框压力测试","conflict/anchor_scores/scores.tsv")]:
        v=read(R/path);h=list(v[0]);sheet(name,h,[[x[k] for k in h] for x in v],[25]*len(h))
    for split,title in [("hard","保留泛化"),("aliases","未见描述")]:
        paths=list((R/split).glob("*/scores.tsv"))+[(R/split/"scores.tsv")]
        d={}
        for p in paths:
            if not p.is_file():continue
            for x in read(p):d[x['method'],x['kind']]=x
        hs=["method","kind","n","snoopy","mickey","prompt_concept","fid","batch_seconds"]
        sheet(title,hs,[[x.get(k) for k in hs] for x in d.values()],[27,22,12,18,18,21,20,20])
    for model, folder in [("sd", R), ("flux", R/"flux")]:
        for title, filename in [("独立复核", "scores.tsv"), ("独立区间", "intervals.tsv")]:
            p = folder/"fresh"/"original_scores"/filename
            if p.exists():
                vals = read(p)
                headers = list(vals[0])
                sheet(model+title, headers, [[r[k] for k in headers] for r in vals], [23]*len(headers))
    visual = R/"blind/summary.tsv"
    if visual.is_file():
        vals = read(visual)
        headers = list(vals[0])
        sheet("同框盲读",headers,[[r[k] for k in headers] for r in vals],[26]*len(headers))
    counts = []
    for model, folder in [("sd",R), ("flux",R/"flux")]:
        for split in ["pilot","confirm","hard","aliases","conflict","fresh"]:
            base = folder/split
            if not base.is_dir():
                continue
            dirs = sorted((base/"metrics").glob("*.json"))
            records = [json.loads(p.read_text()) for p in dirs]
            images = list(base.glob("*/*/*.png"))
            linked = {p.stat().st_ino for p in images}
            counts.append([model,split,len(set(r["method"] for r in records)),len(records),
                           sum(r["n"] for r in records),len(images),len(linked)])
    headers = ["模型","阶段","已评方法数","方法×类别","已评图像行(含归档)","本轮PNG路径数","本阶段唯一PNG文件数"]
    sheet("实际规模",headers,counts,[15,18,20,20,28,23,26])
    with (R/"sample_counts.tsv").open("w") as f:
        out = csv.writer(f, delimiter="\t")
        out.writerow(headers)
        out.writerows(counts)
    dst=R/"多指标改进对照.xlsx";w.save(dst)
    assert len(load_workbook(dst,read_only=True).sheetnames)>=10
    selected = {dst, R/"RESULTS.md", R/"previews/index.tsv", R/"previews/README.md"}
    for pattern in ("*.tsv", "*selection.json", "checks.json", "fit.json", "flux/fit.json",
                    "**/scores.tsv", "**/per_image.tsv", "**/all_fid.tsv", "**/intervals.tsv", "**/contrasts.tsv",
                    "previews/*/*/contact.jpg", "blind/*.tsv", "blind/*.jpg"):
        selected.update(R.glob(pattern))
    selected.update(Path("reproduction/refine").glob("*.py"))
    selected.update([Path("reproduction/refine/run.sh"),Path("reproduction/refine/README.md"),
                     Path("reproduction/extensions/flux_joint.py")])
    with zipfile.ZipFile(R/"多指标实验数据与预览.zip","w",zipfile.ZIP_DEFLATED,compresslevel=4) as z:
        for f in sorted(selected):
            if f.is_file():
                z.write(f, str(f))
if __name__=="__main__":main()
