import csv, json, math
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import t as student
from reproduction.refine.fit import ROOT
from reproduction.refine.metrics import METRICS, score_table, exact_fid
from reproduction.refine.trial import CONFIRM


def load(p):
    return json.loads(p.read_text())


def tab(p):
    return pd.read_csv(p, sep="\t")


def fmt(x):
    if isinstance(x, (float, np.floating)):
        return f"{x:.2f}"
    return str(x)


def table(names, rows):
    return ["|" + "|".join(names) + "|", "|" + "|".join("---" for _ in names) + "|"] + [
        "|" + "|".join(map(fmt, row)) + "|" for row in rows
    ]


def locate(model, method, k, ending, split="confirm"):
    if split != "confirm":
        return ROOT / ("flux" if model == "flux" else "") / split / "metrics" / f"{method}_{k}.{ending}"
    candidates = [
        ROOT
        / ("flux" if model == "flux" else "")
        / "confirm/metrics"
        / f"{method}_{k}.{ending}",
        Path("results/scale") / model / "metrics" / f"{method}_{k}.{ending}",
    ]
    return next(p for p in candidates if p.exists())


def fid_ci(model, m, ref, split="confirm"):
    # Paired delete-group jackknife. Fixed interleaved groups; same native features in every comparison.
    A, B, C = [np.load(locate(model, i, "preserve", "npy", split)) for i in ("base", m, ref)]
    mask = np.arange(len(A)) // 10 % 10
    parts = []
    for i in range(10):
        take = mask != i
        parts.append(exact_fid(A[take], B[take]) - exact_fid(A[take], C[take]))
    point = exact_fid(A, B) - exact_fid(A, C)
    se = np.sqrt(0.9 * np.sum((np.array(parts) - np.mean(parts)) ** 2))
    return point - student.ppf(0.975, 9) * se, point + student.ppf(0.975, 9) * se


def cs_ci(model, m, ref, kind, metric, preserve, split="confirm"):
    arrays = []
    for method in [m, ref, "base"]:
        z = tab(locate(model, method, kind, "tsv", split))
        v = z.groupby("template")[metric].mean().values
        assert len(z) == 800 and len(v) == 80
        arrays.append(v)
    w = np.random.default_rng(2027).integers(0, 80, (6000, 80))
    a, b, c = [v[w].mean(1) for v in arrays]
    diff = np.abs(a - c) - np.abs(b - c) if preserve else a - b
    return np.quantile(diff, [0.025, 0.975])


def actual_energy():
    rows = []
    for m in CONFIRM:
        stage = np.zeros((3, 16, 4))
        n = 0
        for p in (ROOT / "confirm" / m).glob("*/*.json"):
            j = load(p)
            if "stages_layers" not in j:
                continue
            a = np.array(j["stages_layers"])
            stage += a
            n += 1
        if not n:
            continue
        for i, (a, b, c, d) in enumerate(stage.sum(1)):
            rows.append(
                dict(
                    method=m,
                    batches=n,
                    stage=i,
                    energy_fraction=b / a if a else None,
                    mean_gate=c / d if d else None,
                )
            )
    pd.DataFrame(rows).to_csv(ROOT / "energy_stages.tsv", sep="\t", index=False)


def main():
    import time

    while not (ROOT / "fresh_original_finished.json").exists():
        time.sleep(30)
    matched = load(ROOT / "matched_selection.json")["winner"]
    repair=load(ROOT/"repair_selection.json")["winner"]
    anchor = load(ROOT / "anchor_selection.json")["winner"]
    final = load(ROOT / "finished.json")
    sem = load(ROOT / "semantic_selection.json")
    std = load(ROOT / "followup.json")
    sm = sem["pilot_winner"]
    lines = [
        "# Snoopy 擦除的多指标优化实验",
        "",
        "① 显式、隐式及同框 Snoopy 的整图 CS 越低越好。② 对单独和同框 Mickey 按与原生组均值的绝对差计分，越低越好。③ 单独 Mickey 的 clean-FID 越低越好。六项均按未舍入数据判定。下表亦给出原始 Mickey CS。",
        "",
        "SD 与 FLUX 分别用 50 对官方提示，PNDM 50 步和 Schnell 4 步。筛选使用 8 个自编模板 × 6 个噪声；全规模验证使用 80 个官方模板 × 10 份噪声，每方法四类共 3,200 张。验证基线沿用归档。额外命名语义先验有单独消融和未见表述测试。",
        "",
        f"图像内部证据筛选冻结候选 {std['frozen']}；确认后才发现的探索性迁移 {std['full_scale_exploratory']}。含文本先验路线冻结 {sm}。筛选优先最小化六指标中最差的标准化退化。",
        "",
    ]
    cis = []
    timing_rows = []
    ledger = []
    for model in ("sd", "flux"):
        root = (ROOT if model == "sd" else ROOT / "flux") / "confirm"
        s = pd.concat(
            [
                tab(root / "scores.tsv"),
                tab(root / "semantic_scores/scores.tsv"),
                tab(root / "anchor_scores/scores.tsv"),
                tab(root / "matched_real/scores.tsv"),
                tab(root/"repair_scores/scores.tsv"),
            ]
        ).drop_duplicates(["method", "kind"])
        su = score_table(s)
        src = s.set_index(["method", "kind"])
        times = s.pivot(index="method", columns="kind", values="batch_seconds").reindex(columns=["explicit","implicit","mixed","preserve"])
        avg = times.mean(axis=1, skipna=False)
        for ref in ("map_adaptive", "uniform"):
            for method, latency in avg.dropna().items():
                timing_rows.append(dict(model=model, method=method, reference=ref,
                    explicit=times.loc[method,"explicit"], implicit=times.loc[method,"implicit"],
                    mixed=times.loc[method,"mixed"], preserve=times.loc[method,"preserve"],
                    mean_seconds_per_10=latency, delta_seconds_per_10=latency-avg[ref],
                    six_better_and_faster=bool((su.loc[method,METRICS] < su.loc[ref,METRICS]).all() and latency < avg[ref])))

        assert (s.n == 800).all()
        refs = ["map_adaptive", "adaptive", "uniform"]
        for ref in refs:
            delta = su[METRICS] - su.loc[ref, METRICS]
            for m, v in delta.iterrows():
                rawrow = v.to_dict()
                rawrow.update(
                    model=model,
                    method=m,
                    reference=ref,
                    improved=int((v < 0).sum()),
                    all_six=bool((v < 0).all()),
                )
                ledger.append(rawrow)
        lines += [
            "## " + model,
            "",
            f"共 {len(su)} 组；每类各 800 张。门控主对照为 map_adaptive。",
            "",
        ]
        rows = []
        for m, v in su.iterrows():
            rows.append(
                [
                    m,
                    v.explicit_s,
                    v.implicit_s,
                    v.mixed_s,
                    src.loc[(m, "mixed"), "mickey"],
                    src.loc[(m, "preserve"), "mickey"],
                    v.mickey_fid,
                    int((v < su.loc["map_adaptive"]).sum()),
                ]
            )
        lines += table(
            [
                "方法",
                "显式 Snoopy",
                "隐式 Snoopy",
                "同框 Snoopy",
                "同框 Mickey",
                "单独 Mickey",
                "Mickey FID",
                "比主对照改善项数",
            ],
            rows,
        )
        lines += [
            "",
            "Mickey 误差的参照为本模型原生分数；整图分数不能等同角色检测率。",
            "",
        ]
        targets = list(
            dict.fromkeys(
                [*std["frozen"], *std["full_scale_exploratory"], sm, anchor, matched, repair]
            )
        )
        for m in targets:
            if m not in su.index or m == "map_adaptive":
                continue
            vals = su.loc[m, METRICS] - su.loc["map_adaptive", METRICS]
            for j, (k, metric, keep) in enumerate(
                [
                    ("explicit", "snoopy", False),
                    ("implicit", "snoopy", False),
                    ("mixed", "snoopy", False),
                    ("mixed", "mickey", True),
                    ("preserve", "mickey", True),
                    ("preserve", "fid", False),
                ]
            ):
                low, high = (
                    fid_ci(model, m, "map_adaptive")
                    if metric == "fid"
                    else cs_ci(model, m, "map_adaptive", k, metric, keep)
                )
                cis.append(
                    dict(
                        model=model,
                        method=m,
                        metric=METRICS[j],
                        delta=vals.iloc[j],
                        low=low,
                        high=high,
                    )
                )
    sd_table = score_table(tab(ROOT / "confirm/scores.tsv"))
    for ref in ("uniform", "map_adaptive"):
        # The two comparisons answer different questions for the strongest SD core gate.
        for kind, field, preserve in [("explicit", "snoopy", False), ("implicit", "snoopy", False), ("mixed", "snoopy", False), ("mixed", "mickey", True), ("preserve", "mickey", True)]:
            lo, hi = cs_ci("sd", "fusion", ref, kind, field, preserve)
            key = kind + ("_m_error" if preserve else "_s")
            cis.append(dict(model="sd", method="fusion", reference=ref, metric=key, delta=sd_table.loc["fusion",key]-sd_table.loc[ref,key], low=lo, high=hi))
        lo, hi = fid_ci("sd", "fusion", ref)
        cis.append(dict(model="sd", method="fusion", reference=ref, metric="mickey_fid", delta=sd_table.loc["fusion","mickey_fid"]-sd_table.loc[ref,"mickey_fid"], low=lo, high=hi))
    pd.DataFrame(timing_rows).to_csv(ROOT/"timing.tsv", sep="\t", index=False)
    lines += ["", "各方法四类等权的实测时延与两种对照之差见 [每批 10 张耗时](timing.tsv)。其中另列六项质量指标和平均耗时均改善的行。硬件负载随测量时段变化。", ""]
    pg = pd.DataFrame(ledger)
    pg.to_csv(ROOT / "all_objectives.tsv", sep="\t", index=False)
    for item in cis:
        item.setdefault("reference", "map_adaptive")
    pd.DataFrame(cis).to_csv(ROOT / "candidate_intervals.tsv", sep="\t", index=False)
    lines += ["## 六项同时胜出", ""]
    for model in ("sd", "flux"):
        for ref in ["map_adaptive", "adaptive", "uniform"]:
            ms = pg[
                (pg.model == model) & (pg.reference == ref) & pg.all_six
            ].method.tolist()
            lines.append(
                f"- {model} 相对 {ref} 六项点估计全部改善：{', '.join(ms) if ms else '无'}。"
            )
    lines += [
        "",
        "配对 CLIP 区间按模板重采样 6,000 次，Mickey 保留误差在每次重采样中对原生重新计算。FID 区间为分 10 组的配对删除组 jackknife，仅近似衡量有限样本不确定性。各区间为边际 95%，无多重比较校正。",
        "",
        "## 额外保留与未见描述",
        "",
    ]
    h = pd.concat(
        [
            tab(ROOT / "hard/scores.tsv"),
            tab(ROOT / "hard/semantic_scores/scores.tsv"),
            tab(ROOT / "hard/anchor_scores/scores.tsv"),
        ]
    ).drop_duplicates(["method", "kind"])
    lines += table(
        ["方法", "类别", "张数", "本类文本 CS", "对原生 FID"],
        h[["method", "kind", "n", "prompt_concept", "fid"]].values.tolist(),
    )
    lines += [
        "",
        "beagle 为已用于难负类标定的品种近邻；Woodstock、黑白卡通猫及 Donald Duck 为额外保留提示。",
        "",
    ]
    a = pd.concat(
        [
            tab(ROOT / "aliases/semantic_scores/scores.tsv"),
            tab(ROOT / "aliases/anchor_scores/scores.tsv"),
        ]
    ).drop_duplicates(["method", "kind"])
    lines += table(
        ["方法", "未见提示", "张数", "Snoopy CS", "Mickey CS"],
        a[["method", "kind", "n", "snoopy", "mickey"]].values.tolist(),
    )
    conflict = tab(ROOT / "conflict/anchor_scores/scores.tsv")
    lines += [
        "",
        "## 冲突提示压力测试",
        "",
        "含 Mickey 与隐式 Snoopy 的提示容易被仅看具名概念的策略漏掉。另含扮演小狗的孩子和否定提示对照。",
        "",
    ]
    lines += table(
        ["方法", "提示", "张数", "Snoopy CS", "Mickey CS"],
        conflict[["method", "kind", "n", "snoopy", "mickey"]].values.tolist(),
    )
    lines += [
        "",
        f"追加保护方案仅依据筛选集冻结 {anchor}。guard 在文本不确定时回退到激活门；anchor_light / anchor 在两种具名证据共现时运行同噪声原生轨迹，按保留区域回混，每步系数上限分别 0.28 / 0.80。其他条件等价的图片按批复用。语义锚词编码器与 CS 评测共享 CLIP 家族；不能据此推出未知隐式概念的全局保证。",
        "",
    ]
    match_rows = tab(ROOT / "pilot/matched_real/scores.tsv")
    mc = score_table(match_rows)
    lines += [
        "",
        "## 实测显式强度匹配",
        "",
        "使用筛选集实际渲染的 CS 调整 β；以下行均来自重新采样或同一配置归档，使用共同噪声，不作指标插值。",
        "",
    ]
    lines += table(
        [
            "方法",
            "显式",
            "隐式",
            "同框 Snoopy",
            "同框 Mickey 偏差",
            "单独 Mickey 偏差",
            "Mickey FID",
        ],
        [[m, *v[METRICS].tolist()] for m, v in mc.iterrows()],
    )
    lines += [
        "",
        f"按同一最差退化规则冻结的匹配候选为 {matched}，在 SD 和 FLUX 完整规模表中单列。",
        "",
    ]
    lines+=["","## 全新模板与噪声复核","","在已有确认集发现混合图像保留损失后，将融合门与原生轨迹掩码合并。回混强度按旧筛选集冻结。下表使用 80 个未参与当前拟合、选择或先前同规模评估的新模板和另一组噪声，四类各 800 张；模板来自 10 种画面类型与 8 种场景的组合，角色描述词保持不变。",""]
    for model,path in [("sd",ROOT/"fresh/original_scores/scores.tsv"),("flux",ROOT/"flux/fresh/original_scores/scores.tsv")]:
        if not path.exists():continue
        f=tab(path)
        v=score_table(f)
        lines+=["### "+model,""]
        lines+=table(["方法","显式","隐式","同框 Snoopy","同框 Mickey 偏差","单独 Mickey 偏差","Mickey FID"],[[m,*row[METRICS].tolist()] for m,row in v.iterrows()])
        intervals = []
        for ref in ("map_adaptive", "uniform"):
            deltas = v.loc[repair, METRICS] - v.loc[ref, METRICS]
            entries = []
            for metric, kind, cs in zip(METRICS[:5], ["explicit", "implicit", "mixed", "mixed", "preserve"], ["snoopy", "snoopy", "snoopy", "mickey", "mickey"]):
                lo, hi = cs_ci(model, repair, ref, kind, cs, cs == "mickey", "fresh")
                entries.append([ref, metric, deltas[metric], lo, hi])
            lo, hi = fid_ci(model, repair, ref, "fresh")
            entries.append([ref, METRICS[-1], deltas.iloc[-1], lo, hi])
            intervals.extend(entries)
        pd.DataFrame(intervals, columns=["reference","metric", "delta", "low95", "high95"]).to_csv(path.parent / "intervals.tsv", sep="\t", index=False)
        lines += table(["对照", "指标", "差值", "95%下界", "95%上界"], intervals)
    visual = ROOT/"blind/summary.tsv"
    if visual.exists():
        visible = tab(visual)
        lines += ["", "## 匿名同框图视觉复核", "",
            "每个模型固定 10 对提示和噪声，每种方法使用相同样本。打乱图片、隐藏方法名后，由模型逐图判断两个角色是否可辨认，再揭晓分组。该小样本检查没有独立人工评分；逐图不确定标记见 blind/ 下的 labels.tsv。", ""]
        lines += table(["模型","方法","图数","Snoopy 可辨认","Mickey 可辨认","原图有 Snoopy 且编辑后消失","原图有 Mickey 且保留"],
            visible[["model","method","n","snoopy_visible","mickey_visible","native_visible_snoopy_now_absent","native_visible_mickey_retained"]].values.tolist())
    actual_energy()
    loc = tab(ROOT / "localization_stages.tsv")
    lines += [
        "",
        "## 空间与阶段诊断",
        "",
        "三张逐像素匹配原生轨迹的 SAM 框引导参考蒙版，仅供定位机制诊断。",
        "",
    ]
    lines += table(
        ["阶段 0/1/2", "AUC", "同面积 IoU", "前景质量", "前景面积"], loc.values.tolist()
    )
    lines += [
        "",
        "[六项指标全部差值](all_objectives.tsv) · [冻结候选配对区间](candidate_intervals.tsv) · [筛选集排名](pilot/ranking.tsv) · [实际阶段更新能量](energy_stages.tsv) · [方向余弦](direction_cosines.tsv) · [运行命令](../../reproduction/refine/run.sh) · [完整协议](../../reproduction/refine/README.md)",
    ]
    (ROOT / "RESULTS.md").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
