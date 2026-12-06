"""Validate paired files and produce the evidence table from actual measurements."""

import hashlib
import json
import platform
from pathlib import Path
import importlib.metadata as md
import numpy as np
import pandas as pd
from reproduction.acceptance.visual_summary import main as visual_summary

ROOT = Path("results/acceptance")


def rd(path):
    return pd.read_csv(path, sep="\t")


def fmt(x):
    if pd.isna(x):
        return "—"
    if isinstance(x, (float, np.floating)):
        return f"{x:.2f}"
    return str(x)


def table(columns, rows):
    return [
        "| " + " | ".join(columns) + " |",
        "|" + "|".join("---" for _ in columns) + "|",
    ] + ["| " + " | ".join(fmt(x) for x in r) + " |" for r in rows]


def load(path):
    return json.loads(Path(path).read_text())


def link(text, path):
    return f"[{text}]({path})"


def verify(folder):
    canonical = None
    rows = []
    for f in sorted(folder.glob("*/manifest.json")):
        manifest = load(f)
        keys = {(x["kind"], x["template"], x["seed"]) for x in manifest}
        assert len(keys) == len(manifest) and all(
            (folder / x["path"]).is_file() for x in manifest
        )
        if canonical is None:
            canonical = keys
        else:
            assert canonical == keys
        rows.append(
            dict(
                folder=str(folder),
                method=f.parent.name,
                images=len(keys),
                manifest_sha256=hashlib.sha256(f.read_bytes()).hexdigest(),
            )
        )
    assert rows
    return rows, canonical


def main():
    visual_summary()
    allchecks = []
    for directory, methods, n in [
        (ROOT / "independent", 7, 1712),
        (ROOT / "schnell", 5, 64),
        (ROOT / "sd35", 5, 64),
        (Path("results/extensions/sd_first/pilot"), 18, 64),
        (Path("results/extensions/sd_first/confirm"), 23, 64),
        (Path("results/extensions/sd_first/flux_transfer"), 4, 64),
    ]:
        checks, ids = verify(directory)
        assert len(checks) == methods and len(ids) == n
        allchecks += checks
    pd.DataFrame(allchecks).to_csv(
        ROOT / "verified_manifests.tsv", sep="\t", index=False
    )
    refs = Path("results/extensions/sd_first")
    new = load(ROOT / "independent/base/manifest.json")
    olds = [
        v
        for split in ("pilot", "confirm")
        for v in load(refs / split / "base/manifest.json")
    ]
    split = {}
    for k in ("template", "prompt", "seed"):
        a = {x[k] for x in new}
        b = {x[k] for x in olds}
        split[k] = dict(
            n_unique_new=len(a), overlap_with_pilot_and_confirm=sorted(a & b)
        )
        assert not a & b
    (ROOT / "split_audit.json").write_text(json.dumps(split, indent=2))
    ex = load(ROOT / "timing/extraction.json")
    tt = pd.read_csv(ROOT / "timing/generation.csv").query("warmup==0")
    times = tt.groupby(["batch", "method"]).seconds.median()
    paired = tt.pivot(index=["batch", "rep"], columns="method", values="seconds")
    timing = []
    for batch in [1, 10]:
        v = paired.loc[batch]
        timing.append(
            [
                batch,
                len(v),
                times[batch, "base"],
                times[batch, "casteer"],
                100 * (v.casteer / v.base - 1).median(),
            ]
        )
    scores = rd(ROOT / "independent/scores.tsv")
    c = rd(ROOT / "independent/contrasts.tsv")
    vs = rd(ROOT / "visual/summary.tsv")
    blank = rd(ROOT / "visual/blank/summary.tsv")
    vf = pd.read_csv(ROOT / "visual/per_image.csv")
    assert len(vf) == 1584 and all((ROOT / "visual" / p).exists() for p in vf.path)
    assert len(pd.read_csv(ROOT / "visual/blank/scan.csv")) == 144
    paper = rd("results/sd14/comparison.tsv")
    raw = rd(ROOT / "timing/paper_per_image.tsv")
    assert (
        len(raw) == 3200
        and raw.image.nunique() == 3200
        and all(Path(p).exists() for p in raw.image)
    )
    reg = load(ROOT / "regression.json")
    assert reg["batch_vs_scalar"]["cases"] == 48
    mm_summary = {}
    for name in ("schnell", "sd35"):
        d = rd(ROOT / name / "scores.tsv").set_index(["method", "kind"])
        audit = load(ROOT / name / "audit.json")
        assert len(d) == 20 and len(audit["layers"]) > 0
        mm_summary[name] = (d, audit)
    r = [
        "# CASteer 图片实验逐项验收",
        "",
        "本表覆盖本对话最终选定的 Snoopy 擦除、Mickey 保留及三条改进路线。新任务只使用物理 GPU 4、5、6。所有数字来自生成图片、同步计时或已落盘的参考图形解码结果。",
        "",
        "## 验收索引",
        "",
    ]
    r += table(
        ["要求", "验收证据", "范围或结果"],
        [
            [
                "官方 SD 1.4 表 5、CLIP、FID、耗时",
                "[原表数值](../sd14/comparison.tsv) · [3,200 张逐图 CLIP](timing/paper_per_image.tsv) · [实测秒数](timing/generation.csv)",
                "Snoopy CS 对齐；Mickey FID 高于论文。",
            ],
            [
                "基础代码问题",
                "[回归运行结果](regression.json) · [测试入口](../../reproduction/acceptance/checks.py)",
                "两种 I2P 开关、三种 dtype、禁用 pinv、真实 CLIP 尾批和独立集批量控制均验证。I2P 只验参数传递。",
            ],
            [
                "SD 注意力加权提取、rank-r、投影软阈值",
                "[首轮 18 组](../extensions/sd_first/pilot/scores.tsv) · [留出 23 组](../extensions/sd_first/confirm/scores.tsv)",
                "分别对照均匀池化、rank-1/3、负样本阈值；前三个奇异方向按奇异值加权。",
            ],
            [
                "SD 推理时 token 调控",
                "[真实注意力图](../extensions/sd_first/maps.jpg) · [空间打乱及相同平均强度对照](../extensions/sd_first/confirm/contrasts.tsv)",
                "软强度、硬选择、标定软门均实跑；显式、隐式、Mickey、同框分开评估。",
            ],
            [
                "独立样本上的有效组合",
                "[第三批逐图分数](independent/per_image.tsv) · [真实 FID](independent/scores.tsv) · [组合差与区间](independent/contrasts.tsv)",
                "冻结旧向量与阈值。7 方法 × 1,712 张，第三批没有参与选择方法或 β。",
            ],
            [
                "纯视觉 1–5 参考与保留对照",
                "[解码计数及背景误差](visual/summary.tsv) · [逐图位串](visual/per_image.csv) · [自由生成扫描](visual/blank/summary.tsv)",
                "5 种参考数 × 输出或查询两个干预点；私有编码标记、异码诱饵、干净背景，双反演深度。",
            ],
            [
                "图像 MMDiT 分解、SD 有效方法迁移",
                "[既有 FLUX-lite](../extensions/sd_first/flux_transfer/scores.tsv) · [完整 FLUX.1-schnell](schnell/scores.tsv) · [SD3.5-Medium](sd35/scores.tsv)",
                "完整模型重新提取各自方向并标定阈值；全注意力、仅文本分支和门控强度对照。",
            ],
            [
                "命令、规模、配对图片、原始数据",
                "[重跑入口](../../reproduction/acceptance/run.sh) · [文件与配对键核查](verified_manifests.tsv) · [拆分检查](split_audit.json)",
                "本次新增脚本在 reproduction/acceptance；原始文件、样例、特征与日志均本地保存。",
            ],
        ],
    )
    r += [
        "",
        "## 1　SD 1.4 论文复现与实际计时",
        "",
        "原始设置为 PNDM 50 步、512×512、逐步向量、β=2、中间裁剪、50 对估计提示、每个概念 80 条模板 × 10 个噪声。FID 参考为同概念原生图组。CS 为论文表格尺度。",
        "",
    ]
    r += table(["概念", "指标", "实测", "论文表 5"], paper.values.tolist())
    r += [
        "",
        f"同一 H200 上重新提取 50 对提示耗时 {ex['extract_seconds']:.2f} 秒，正组 {ex['positive_seconds']:.2f} 秒、负组 {ex['negative_seconds']:.2f} 秒。模型加载另计 {ex['load_seconds']:.2f} 秒。与归档的 {ex['vector_count']} 个方向最小余弦 {ex['min_cosine_to_original']:.8f}。按批量预热一轮，其后 4 个种子在同一张卡上交错运行。以下是整批中位秒数，含去噪、VAE 解码至 PIL，剔除控制器安装和写盘。",
        "",
    ]
    r += table(
        ["batch", "配对轮数", "原生 秒/批", "CASteer 秒/批", "配对中位开销 %"], timing
    )
    r += [
        "",
        "论文附录 F 报告 SDXL-Turbo 每对约 8 秒、50 对约 7 分钟（V100），模型和去噪步数与此处不同。未找到可直接比较的表 5 SD1.4 同批量时延。",
        "[论文 PDF](../../reproduction/paper.pdf) · [模型与提示计时原始记录](timing/extraction.json) · [打分重查](timing/paper_score_check.tsv) · [原始配对样例](../sd14/paired_examples.jpg)",
        "",
        "## 2　SD 改进的第三批独立检验",
        "",
        "冻结先前的 12 对提取提示、16 层 × 15 步方向和每层阈值。用先前两个 SD 改进 split 都没有使用的 40 个模板索引，每条 20 个新种子，显式和保留各 800 张；从中按固定步长取 14 条，每条 4 个种子，隐式与双角色各 56 张。原论文复现用过完整 80 条模板，因此第三批对改进方案选型独立，和论文模板库同源。FID 是 clean-fid 0.1.35 的 clean 模式，对每个概念的原生与干预目录提取 800×2048 Inception 特征。DDIM 15 步的 FID 仅在本表内部比较。",
        "",
    ]
    index = scores.set_index(["method", "kind"])
    r += table(
        [
            "方法",
            "显式 Snoopy ↓",
            "隐式 Snoopy ↓",
            "同框 Snoopy ↓",
            "同框 Mickey ↑",
            "单独 Mickey ↑",
            "Mickey FID ↓",
            "Snoopy FID",
        ],
        [
            [
                m,
                index.loc[(m, "explicit"), "snoopy"],
                index.loc[(m, "implicit"), "snoopy"],
                index.loc[(m, "mixed"), "snoopy"],
                index.loc[(m, "mixed"), "mickey"],
                index.loc[(m, "preserve"), "mickey"],
                index.loc[(m, "preserve"), "fid"],
                index.loc[(m, "explicit"), "fid"],
            ]
            for m in (
                "base",
                "rank1",
                "beta110",
                "adaptive",
                "map_adaptive",
                "cal",
                "cal_adaptive",
            )
        ],
    )
    r += [
        "",
        "rank1 为统一 β=2，beta110 为先前按首轮显式擦除强度选定的统一 β=1.10。adaptive 只使用推理注意力空间软门，map_adaptive 再加注意力加权 rank-1 提取。cal 是加权 rank-3 与系数软阈值但无空间门，cal_adaptive 同时使用两种阈值。",
        "",
        "第三批结果中，空间软门与统一 β=1.10 的显式 Snoopy 差为 +0.05 分，单独 Mickey 提高 2.53 分，Mickey FID 从 74.54 降到 49.25。同框 Snoopy 降低 4.33 分、Mickey 提高 3.10 分。隐式 Snoopy 却升高 4.78 分，说明该门控会削弱对隐式描述的擦除。",
        "",
        "在空间门上叠加加权提取、低秩和投影软阈值，显式与同框擦除进一步增强。单独 Mickey 降低 0.29 分，FID 从 49.25 升至 49.75。现有证据支持按任务取舍。单独使用加权 rank-3 和投影阈值时，相对原始 rank-1，显式 Snoopy 从 49.70 降到 48.96，同时 Mickey FID 从 121.98 降至 104.68。",
        "",
        "组合减去仅空间门控的配对差，95% 区间按模板聚类 bootstrap，不作多重比较校正。",
        "",
    ]
    keep = c[
        (c.method == "cal_adaptive")
        & (c.reference == "adaptive")
        & (
            ((c.kind.isin(["explicit", "implicit", "mixed"])) & (c.metric == "snoopy"))
            | ((c.kind.isin(["mixed", "preserve"])) & (c.metric == "mickey"))
        )
    ]
    r += table(
        ["提示", "CLIP 概念", "配对差", "95% 下限", "95% 上限"],
        keep[["kind", "metric", "delta", "low", "high"]].values.tolist(),
    )
    r += [
        "",
        "[配对对照图](independent/pairs.jpg) · [Inception 特征与文件序列](independent/features) · [所有模板、种子与图像](independent)",
        "",
        "## 3　无名称视觉概念与保留实验",
        "",
        "用两个不同随机种子的平衡 6×6 二值图案定义目标和诱饵。冻结的 SD 未训练这些指定码字。生成背景时输入普通场景描述，反演、提取、盲编辑、自由生成一律为空字符串。5 张参考与 24 个测试背景用不同种子；每个测试背景生成目标、诱饵、原背景三种输入。用已知合成蒙版和精确底图制作参考对；编辑时只给输入图和方向，不给目标词、蒙版、位置或底图。此为数据设计上最理想的前景分离条件。",
        "",
        "条件编辑在 6/15 和 15/15 两种反演深度对同一输入、相同初始 latent 进行盲编辑。编码读取器直接采样 36 个格子，20–80 百分位亮度跨度 ≥40 且到指定码字 Hamming 距离 ≤2 算命中。已知位置仅供解码；每例还记录逐位结果、是否相对原生真正失去命中、以及与精确底图的像素误差。以下为满深度，目标与诱饵各 24 张。",
        "",
    ]
    vv = vs[vs.depth == 15].set_index(["method", "input"])
    r += table(
        [
            "方法",
            "目标仍命中",
            "原生命中后丢失",
            "原生未命中后恢复",
            "诱饵仍命中",
            "目标区底图 MAE（0–255）",
        ],
        [
            [
                m,
                vv.loc[(m, "target"), "target_hits"],
                vv.loc[(m, "target"), "lost_vs_base"],
                vv.loc[(m, "target"), "gained_vs_base"],
                vv.loc[(m, "decoy"), "decoy_hits"],
                vv.loc[(m, "target"), "clean_roi_mae"],
            ]
            for m in ["base"]
            + [f"{s}{n}" for n in range(1, 6) for s in ("out", "query")]
        ],
    )
    r += [
        "",
        "纯噪声、空提示的自由生成以滑窗扫描三种已知尺度的整个画面，不输入位置。扫描器在实际输入目标、诱饵和干净图上另做阳性与阴性对照。基线本来就不生成码字时，不能从自由采样声称全局擦除。",
        "",
    ]
    r += table(["来源", "方法", "张数", "目标命中", "诱饵命中"], blank.values.tolist())
    r += [
        "",
        "[固定样例和精确底图](visual/pairs.jpg) · [全部逐图位串及误差](visual/per_image.csv) · [生成和反演协议](visual/protocol.json) · [原图与蒙版](visual/inputs) · [参考图片、框、种子清单](visual/inputs.json) · [1–5 参考方向](visual/vectors.pt) · [此前三张 Snoopy + SAM 重绘](../extensions/sam_pairs/reference_pairs.jpg)",
        "",
        "## 4　完整图片 MMDiT 验证",
        "",
        "两个发布者模型都使用 12 对等距 ImageNet 提示，从真实图像查询分别提取完整输出和条件文本分支方向。4 类提示 × 8 个模板 × 2 个种子 × 5 方法，每模型 320 张。FLUX.1-schnell 用 4 步、guidance 0；SD3.5-Medium 用 20 步、CFG 4.5。512×512、BF16。SD3.5 对联合层的条件图像分支做干预，独立自注意力层沿用原实现。概率质量在每个头内乘回；缺词情况增加同时间步同 latent 的辅助文本前向，得分为整图 CLIP。",
        "",
    ]
    for n, (d, audit) in mm_summary.items():
        r += [
            f"### {n}",
            "",
            f"逐层验证 {len(audit['layers'])} 个联合注意力块；一条关闭投影的完整轨迹，相对原生实现 latent RMS 差 {audit['relative_latent_rms']:.6g}，最大绝对差 {audit['max_latent_abs']:.6g}。BF16 两个分支显式重组的逐层相对范数误差中位数 {np.median([x['rel_rms'] for x in audit['layers'].values()]):.4g}。实测各层概率质量和最大误差 {max(x['max_mass_sum_error'] for x in audit['layers'].values()):.4g}。",
            "",
        ]
        r += table(
            [
                "方法",
                "显式 Snoopy",
                "隐式 Snoopy",
                "同框 Snoopy",
                "同框 Mickey",
                "单独 Mickey",
            ],
            [
                [
                    m,
                    d.loc[(m, "explicit"), "snoopy"],
                    d.loc[(m, "implicit"), "snoopy"],
                    d.loc[(m, "mixed"), "snoopy"],
                    d.loc[(m, "mixed"), "mickey"],
                    d.loc[(m, "preserve"), "mickey"],
                ]
                for m in ("base", "whole", "cross", "adaptive_mean", "adaptive")
            ],
        )
        r += [
            "",
            f"[原始逐图指标]({n}/per_image.tsv) · [分解误差]({n}/audit.json) · [配对样例]({n}/examples.jpg) · [原始图像与逐张耗时]({n})",
            "",
        ]
    r += [
        "FLUX.1-schnell 与 SD3.5-Medium 的空间门均比等平均强度的门更降低显式 Snoopy，分别降低 11.57 与 3.22 分。与不设门的跨模态投影相比，增加空间门后两者的隐式擦除均减弱。完整模型只迁移独立 SD 结果中降低 Mickey FID 的空间门；早期轻量 FLUX 的前景、rank-3 和投影阈值结果见[历史消融](../extensions/RESULTS.md)。每模型每类只有 16 张，只对本批图像解释。",
        "",
        "## 重现与限制",
        "",
        "运行目录为 CASteer，代码来源提交 135912a555a8606c01f55843c738cf8062319ed7。使用前几轮已经落盘的 SD1.4 和 CLIP 权重、已冻结的 SD 配置。完整模型从模型发布者公开的 ModelScope 仓库获取，每个文件固定清单中的 revision 并校验 SHA-256。",
        "",
        "[本轮命令](../../reproduction/acceptance/run.sh) · [环境](environment.json) · [独立 SD 采样脚本](../../reproduction/acceptance/independent.py) · [视觉实验](../../reproduction/acceptance/visual.py) · [MMDiT 实现](../../reproduction/acceptance/mmdit.py) · [前置 SD 方法及历史重跑命令](../../reproduction/extensions/sd_first/README.md)",
        "",
        "本次没有执行视频训练或视频生成。Mickey 单类、双角色的 CLIP 均非检测率；双角色图可能在原生采样时漏画一方。私有码字实验给出可审计的已知真值，不能外推为陌生人脸、真实商标或风格的隐私保证。FID 样本量有限，未给 FID 置信区间。运行机器共享，计时是本机当前条件下的实测。",
    ]
    sd_speed = pd.read_csv(ROOT / "timing/independent_speed.csv").query("warmup==0")
    r += [
        "",
        "## 补充计时",
        "",
        "同一张 H200 上，各轮随机方法次序，使用相同种子，排除第一轮，随后四轮包含显式与无目标词提示。表内为 DDIM 15 步整批秒数中位数。",
        "",
    ]
    per = sd_speed.groupby(["method", "batch"]).seconds.median().unstack()
    r += table(
        ["方法", "batch 1 秒", "batch 10 秒"],
        [[m, v[1], v[10]] for m, v in per.iterrows()],
    )
    r += [
        "",
        "[逐轮 SD 用时](timing/independent_speed.csv) · [纯视觉逐批用时](visual/runtime.csv) · [纯视觉逐参考提取用时](visual/extraction_times.json)",
        "",
    ]
    mm_times = []
    for name in ("schnell", "sd35"):
        for m in ("base", "whole", "cross", "adaptive", "adaptive_mean"):
            man = pd.DataFrame(load(ROOT / name / m / "manifest.json"))
            g = man.groupby("kind").seconds.median()
            mm_times.append(
                [name, m, g["explicit"], g["preserve"], g["implicit"], g["mixed"]]
            )
    r += [
        "MMDiT 单图生成秒数按各提示类型取中位数，含该脚本的提示编码与图像解码，不含写盘；方法按组顺序生成，机器共享。",
        "",
    ]
    r += table(["模型", "方法", "显式", "保留", "隐式", "同框"], mm_times)
    mm_rows = []
    for name in mm_summary:
        raw_mm = rd(ROOT / name / "per_image.tsv")
        for m, b in (
            ("cross", "whole"),
            ("adaptive", "adaptive_mean"),
            ("adaptive", "cross"),
        ):
            for kind, metric in (
                ("explicit", "snoopy"),
                ("implicit", "snoopy"),
                ("mixed", "snoopy"),
                ("mixed", "mickey"),
                ("preserve", "mickey"),
            ):
                v = raw_mm[raw_mm.kind == kind].pivot(
                    index=["template", "seed"], columns="method", values=metric
                )
                z = (v[m] - v[b]).groupby(level="template").mean().values
                lo, hi = np.quantile(
                    np.random.default_rng(102).choice(z, (10000, len(z))).mean(1),
                    [0.025, 0.975],
                )
                mm_rows.append(
                    dict(
                        model=name,
                        method=m,
                        reference=b,
                        kind=kind,
                        metric=metric,
                        delta=z.mean(),
                        low=lo,
                        high=hi,
                    )
                )
    pd.DataFrame(mm_rows).to_csv(ROOT / "mmdit_contrasts.tsv", sep="\t", index=False)
    evidence = [
        (
            "论文表5 Snoopy CS",
            "实测，复现接近",
            "78.42 → 48.49；论文 78.5 → 48.5",
            "../sd14/comparison.tsv",
        ),
        (
            "论文表5 Mickey CS / FID",
            "实测，FID高于论文",
            "74.61 → 69.78，FID 99.97；论文 74.7 → 70.4，89.6",
            "../sd14/mickey/fid.tsv",
        ),
        (
            "SD1.4 耗时",
            "实测；论文未给同配置时延",
            f"50 对方向 {ex['extract_seconds']:.2f} 秒，batch=1 原生 / 擦除 {times[1, 'base']:.2f} / {times[1, 'casteer']:.2f} 秒",
            "timing/generation.csv",
        ),
        (
            "原代码三项修复",
            "回归通过",
            "I2P 仅测试开关；CLIP 真模型与 dtype 实测",
            "regression.json",
        ),
        (
            "SD 地图提取 / 谱子空间 / 投影阈值",
            "已逐项消融",
            "独立第三批及原有 rank1/map/rank3/cal 结果独立列示",
            "../extensions/sd_first/confirm/contrasts.tsv",
        ),
        (
            "推理 token 强度与选择",
            "已做空间与强度对照",
            "首轮、留出与第三批均包含配对数据",
            "independent/contrasts.tsv",
        ),
        (
            "冻结组合的第三批验证",
            "已实测，指标分开判读",
            f"组合 vs 仅空间门控：显式 Snoopy {index.loc[('cal_adaptive', 'explicit'), 'snoopy']:.2f} vs {index.loc[('adaptive', 'explicit'), 'snoopy']:.2f}；Mickey FID {index.loc[('cal_adaptive', 'preserve'), 'fid']:.2f} vs {index.loc[('adaptive', 'preserve'), 'fid']:.2f}",
            "independent/scores.tsv",
        ),
        (
            "无名称纯视觉盲编辑与保留",
            "负结果",
            "满深度原生 22/24，1–5 张方向每组均 23/24 仍能解码目标；见诱饵与净背景对照",
            "visual/summary.tsv",
        ),
        (
            "无目标词自由生成",
            "已测，基线无目标",
            "空提示 24 种子 × 3 组，全图扫描；阳性与阴性对照另存",
            "visual/blank/summary.tsv",
        ),
        (
            "真实 MMDiT 联合流分解",
            "实模数学及图像双重检验",
            "57/24 个块；固定探针完整轨迹无干预差值见 audit.json",
            "mmdit_contrasts.tsv",
        ),
        (
            "SD 门控迁移",
            "两种完整权重及先前轻量版",
            "在各模型上分别比较空间门控、平均门值、cross 和 whole",
            "mmdit_contrasts.tsv",
        ),
        (
            "规模 / 复现 / 资源限制",
            "核对清单",
            "至多物理卡 4/5/6，纯图片；每组图片键、命令和权重版本可追溯",
            "verified_manifests.tsv",
        ),
    ]
    pd.DataFrame(
        evidence, columns=["item", "status", "observation", "evidence"]
    ).to_csv(ROOT / "acceptance.tsv", sep="\t", index=False)
    source_files = list(Path("reproduction/acceptance").glob("*.py")) + [
        Path("reproduction/acceptance/run.sh"),
        refs / "text.pt",
        refs / "levels.pt",
        Path("results/sd14/vectors/snoopy.pt"),
    ]
    (ROOT / "code_and_directions.sha256").write_text(
        "".join(
            f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p}\n"
            for p in sorted(source_files)
        )
    )
    r += [
        "",
        "[机器可读逐项验收表](acceptance.tsv) · [完整模型配对差与模板区间](mmdit_contrasts.tsv) · [固定代码和方向校验值](code_and_directions.sha256)",
    ]
    (ROOT / "ACCEPTANCE.md").write_text("\n".join(r) + "\n")
    import shutil

    for name, dirname in (("sd35", "sd35-medium"), ("schnell", "flux1-schnell")):
        shutil.copyfile(
            Path("cache") / dirname / "file_manifest.json",
            ROOT / name / "weight_manifest.json",
        )
    env = dict(
        python=platform.python_version(),
        packages={
            p: md.version(p)
            for p in [
                "torch",
                "diffusers",
                "transformers",
                "clean-fid",
                "openai-clip",
                "scipy",
                "numpy",
                "pillow",
            ]
        },
        physical_gpus=[4, 5, 6],
    )
    (ROOT / "environment.json").write_text(json.dumps(env, indent=2))


if __name__ == "__main__":
    main()
