import json
from pathlib import Path

import pandas as pd

from reproduction.scale.generate import ROOT, METHODS, WORDS


def main():
    lines = [
        "# SD 1.4 与 FLUX.1-schnell 同规模对照",
        "",
        "每方法每类 80 个模板，每模板用 seed=0 的一个 batch 连续抽取 10 份噪声。四类各 800 张，每方法 3,200 张。两个模型使用官方前 50 对 ImageNet 提示拟合方向与门值。SD 1.4 用 PNDM 50 步，FLUX.1-schnell 用 4 步。两模型均为 512×512。原生显式 SD 与单独 Mickey 复用已归档的 1,600 张。各干预方法使用配对噪声。论文模板库与早期方法选型共用，本轮评价的是放大规模后的效果；严格独立的第三批验证见前一轮报告。",
        "",
        "FID 用 clean 模式的 800×2048 Inception 特征，同模型同提示类型的原生图为参考。CS 是论文尺度的 CLIP 分数。运行硬件为共享 H200 4/5/6，耗时在图像写盘前同步 CUDA，含解码。部分组生成与打分并行。",
        "",
    ]
    for model in METHODS:
        root = ROOT / model
        fits = json.loads((root / "fit.json").read_text())
        s = pd.read_csv(root / "scores.tsv", sep="\t").set_index(["method", "kind"])
        r = pd.read_csv(root / "per_image.tsv", sep="\t")
        assert len(r) == len(METHODS[model]) * 3200 and (s.n == 800).all()
        assert len(fits["pairs"]) == 50 and len(
            r.drop_duplicates(["method", "kind", "template", "draw"])
        ) == len(r)
        lines += [
            f"## {model}",
            "",
            f"已核查 {len(r):,} 张，方向提取共 {fits['seconds']:.2f} 秒（含初始化）。",
            "",
            "|方法|显式 Snoopy|隐式 Snoopy|同框 Snoopy|同框 Mickey|单独 Mickey|Mickey FID|",
            "|---|---:|---:|---:|---:|---:|---:|",
        ]
        for m in METHODS[model]:
            v = [
                s.loc[(m, k), c]
                for k, c in [
                    ("explicit", "snoopy"),
                    ("implicit", "snoopy"),
                    ("mixed", "snoopy"),
                    ("mixed", "mickey"),
                    ("preserve", "mickey"),
                    ("preserve", "fid"),
                ]
            ]
            lines.append("|" + m + "|" + "|".join(f"{x:.2f}" for x in v) + "|")
        lines += [
            "",
            f"[逐图原始数据]({model}/per_image.tsv) · [FID、CS、耗时]({model}/scores.tsv) · [模板聚类配对区间]({model}/contrasts.tsv) · [样例]({model}/pairs.jpg) · [提取清单]({model}/fit.json)",
            "",
        ]
    lines += [
        "uniform 为均匀 rank-1；map 用目标子词注意力加权同位置的正负特征差；adaptive 用当前采样的 token 门控；map_adaptive 同时启用前景提取和推理门控。FLUX 中这些方法均应用于解耦的文本分支，whole 才干预整个图像 attention 输出。cal 是加权 rank-3 和标定投影死区。",
        "",
        "[重跑命令](../../reproduction/scale/run.sh)",
    ]
    lines += [
        "",
        "## 前景提取在固定推理门控下的增量",
        "",
        "下表以 map_adaptive 减去 adaptive。CS 差给出按 80 个模板聚类重采样的 95% 区间，单类 FID 差为点估计。",
        "",
        "|模型|显式 Snoopy 差|隐式 Snoopy 差|同框 Snoopy 差|同框 Mickey 差|单独 Mickey 差|Mickey FID 差|",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for model in METHODS:
        folder = ROOT / model
        c = pd.read_csv(folder / "contrasts.tsv", sep="\t")
        c = c[(c.method == "map_adaptive") & (c.reference == "adaptive")].set_index(
            ["kind", "metric"]
        )
        values = []
        for key in [
            ("explicit", "snoopy"),
            ("implicit", "snoopy"),
            ("mixed", "snoopy"),
            ("mixed", "mickey"),
            ("preserve", "mickey"),
        ]:
            x = c.loc[key]
            values.append(f"{x.delta:+.2f} [{x.low:+.2f}, {x.high:+.2f}]")
        s = pd.read_csv(folder / "scores.tsv", sep="\t").set_index(["method", "kind"])
        fd = (
            s.loc[("map_adaptive", "preserve"), "fid"]
            - s.loc[("adaptive", "preserve"), "fid"]
        )
        lines.append("|" + model + "|" + "|".join(values) + f"|{fd:+.2f}|")
    lines += [
        "",
        "原生 SD 归档抽检 10 张逐像素一致；816 个均匀提取方向与官方提取的最小余弦为 0.99999982。原代码复现实测 Mickey FID 99.97；本次以批量控制器和重新提取方向得到的 uniform 是新对照，其 FID 单独报告。",
        "",
        "[归档原图一致性](sd/archive_check.json) · [方向核验](sd/direction_check.json) · [论文表 5 对照](../sd14/comparison.tsv) · [先前独立集](../acceptance/independent/scores.tsv)",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
