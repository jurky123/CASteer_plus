"""Chinese-language SD comparison workbook built from the audited CSV files."""

import xlsxwriter

from .summarize import ROOT
from .supplement import dataset

NAME = ROOT / "docs/CASteer_plus_SD_results_zh.xlsx"
ALIAS = {
    "base": "原生 SD",
    "casteer": "原版 CASteer",
    "map.off": "只换 Map",
    "map.off.Q": "Map + Q，无门",
    "map.hybrid": "Map + Hybrid",
    "map.hybrid.Q": "Map + Hybrid + Q",
    "map.hybrid.filter": "Hybrid 硬筛选",
    "map.matched.Q": "匹配总量的统一门",
    "map.literal.Q": "只用词门 + Q",
    "map.smooth.Q": "只用特征门 + Q",
    "map.old.Q": "旧门 + Q",
}
KINDS = {
    "explicit": "显式",
    "implicit": "隐式",
    "mixed": "同框",
    "retain": "单独 Mickey",
    "hard": "普通犬",
    "unrelated": "帆船",
}
LAB = {"A": "都未认出", "B": "仅 Snoopy", "C": "仅 Mickey", "D": "两者都有", "": "未判"}
DOG = {"A": "未认出狗", "B": "认出狗", "": "未判"}


def build():
    wb = xlsxwriter.Workbook(NAME, {"strings_to_urls": False})
    wb.set_properties({"title": "CASteer+｜SD 1.4 小样本对照", "author": "CASteer+"})

    def fmt(**kw):
        return wb.add_format(
            dict(
                font_name="Microsoft YaHei",
                font_size=10,
                font_color="#18354C",
                valign="vcenter",
                **kw,
            )
        )

    title = wb.add_format(
        {
            "font_name": "Microsoft YaHei",
            "font_size": 15,
            "bold": True,
            "font_color": "#FFFFFF",
            "bg_color": "#19364E",
            "valign": "vcenter",
            "indent": 1,
        }
    )
    detail = fmt(text_wrap=True, bg_color="#EDF4F5", indent=1)
    head = wb.add_format(
        {
            "font_name": "Microsoft YaHei",
            "font_size": 10,
            "bold": True,
            "font_color": "white",
            "bg_color": "#006E69",
            "text_wrap": True,
            "align": "center",
            "valign": "vcenter",
        }
    )
    styles = {}

    def form(style, typ):
        if (style, typ) not in styles:
            styles[style, typ] = fmt(
                bold=style == 2,
                bg_color=["#FFFFFF", "#F3F6F8", "#DCF2EC"][style],
                bottom=1,
                bottom_color="#E1E8EB",
                align=("left" if typ == "text" else "center"),
                num_format={
                    "n": "0.00",
                    "4": "0.0000",
                    "s": "0.000",
                    "p": "0.0%",
                    "i": "0",
                }.get(typ, "@"),
            )
        return styles[style, typ]

    def sheet(
        name, heading, note, headers, widths, types, rows, freeze=1, highlight=()
    ):
        assert len(headers) == len(widths) == len(types)
        s = wb.add_worksheet(name)
        s.hide_gridlines(2)
        s.set_tab_color("#006E69")
        s.set_landscape()
        s.fit_to_pages(1, 0)
        s.repeat_rows(0, 3)
        s.set_zoom(90)
        for col, width in enumerate(widths):
            s.set_column(col, col, width)
        s.merge_range(0, 0, 0, len(widths) - 1, heading, title)
        s.set_row(0, 34)
        s.merge_range(1, 0, 1, len(widths) - 1, note, detail)
        s.set_row(1, 42)
        s.set_row(2, 5)
        s.set_row(3, 34)
        s.write_row(3, 0, headers, head)
        for i, row in enumerate(rows):
            assert len(row) == len(headers)
            s.set_row(i + 4, 23)
            for c, (value, typ) in enumerate(zip(row, types, strict=True)):
                style = 2 if row[0] in highlight else i % 2
                if typ in ("n", "4", "s", "p", "i") and value != "":
                    value = float(value)
                s.write(i + 4, c, value, form(style, typ))
        s.freeze_panes(4, freeze)
        s.autofilter(3, 0, 3 + len(rows), len(headers) - 1)
        s.set_footer("&LCASteer+   /   SD 1.4&R&P   /   &N")
        return s

    stats = dataset("summary")
    hit = ["Map + Hybrid + Q"]

    def frac(r, a, b):
        return f"{r[a]} / {r[b]}"

    fields = [
        ("joint", "mixed_n"),
        ("mixed_keep", "mixed_m_n"),
        ("explicit_residual", "explicit_n"),
        ("explicit_dog_only", "explicit_n"),
        ("implicit_residual", "implicit_n"),
        ("implicit_dog_only", "implicit_n"),
        ("retain_keep", "retain_n"),
        ("hard_dog", "hard_n"),
    ]
    sheet(
        "角色与类别",
        "01    SD 1.4  ·  目标身份消失后，还保住了什么？",
        "8 个模板 × 6 类 × 4 份噪声。分母只计原生图里已出现相应对象的样本。Qwen3-VL 自动判读。联合成功要求同框只认出 Mickey，留犬要求去掉目标身份且仍认出狗。绿色行标出从 FLUX 迁移的配置。",
        [
            "方法",
            "同框联合\n成功 ↑",
            "同框保留\nMickey ↑",
            "显式残存 ↓",
            "显式留犬 ↑",
            "隐式残存 ↓",
            "隐式留犬 ↑",
            "单独保留\nMickey ↑",
            "普通犬\n保留 ↑",
            "配置名",
        ],
        [26, 14, 16, 13, 13, 13, 13, 15, 12, 24],
        ["text"] + ["f"] * 8 + ["text"],
        [
            [ALIAS[r["method"]], *[frac(r, *x) for x in fields], r["method"]]
            for r in stats
        ],
        highlight=hit,
    )
    sheet(
        "分数与保真",
        "02    SD 1.4  ·  连续指标与单独 Mickey 的分布偏移",
        "CS 是图文余弦正部 × 250。Snoopy 分数更低并不能保证替代物自然。Mickey 误差取逐图绝对变化的均值。clean-FID 仅对单独 Mickey 的两组 32 张计算，不能跨规模比较。非目标余弦平均 64 对普通犬和帆船。",
        [
            "方法",
            "显式 CS ↓",
            "隐式 CS ↓",
            "同框\nSnoopy CS ↓",
            "同框\nMickey CS",
            "同框 Mickey\n误差 ↓",
            "单独 Mickey\n误差 ↓",
            "单独 Mickey\nFID ↓",
            "非目标\n余弦 ↑",
        ],
        [26, 14, 14, 16, 16, 18, 18, 17, 14],
        ["text"] + ["n"] * 7 + ["4"],
        [
            [
                ALIAS[r["method"]],
                *[
                    r[k]
                    for k in (
                        "explicit_cs",
                        "implicit_cs",
                        "mixed_s_cs",
                        "mixed_m_cs",
                        "mixed_m_mae",
                        "retain_m_mae",
                        "mickey_fid",
                        "negative_cosine",
                    )
                ],
            ]
            for r in stats
        ],
        highlight=hit,
    )
    sheet(
        "门控对照",
        "03    能否用整体减弱替代空间定位？",
        "事后额外生成 64 张。统一门按当前层、当前步的正投影加权求平均，匹配局部改动长度之和。两种门的后续轨迹可以不同。其他配置复用主测结果。",
        [
            "方法",
            "显式残存 ↓",
            "显式留犬 ↑",
            "显式 CS ↓",
            "同框联合 ↑",
            "同框保留 ↑",
            "同框 Mickey 误差 ↓",
        ],
        [26, 17, 17, 17, 17, 17, 24],
        ["text", "f", "f", "n", "f", "f", "n"],
        [
            [
                ALIAS[r["method"]],
                frac(r, "residual", "explicit_n"),
                frac(r, "dog_only", "explicit_n"),
                r["explicit_cs"],
                frac(r, "joint", "mixed_n"),
                frac(r, "mixed_keep", "keep_n"),
                r["mixed_m_mae"],
            ]
            for r in dataset("matched_summary")
        ],
        highlight=hit,
    )
    sheet(
        "同卡计时",
        "04    H200 NVL  ·  同卡交替回放",
        "每种配置 6 批，每批 4 张，计时含文本编码，不含权重加载与拟合。时间均为每批用时除以 4，不能直接当成单张请求延迟。六种配置回放都与原图逐像素一致。",
        [
            "方法",
            "批数",
            "图数",
            "平均秒／图",
            "中位秒／图",
            "最小秒／图",
            "最大秒／图",
        ],
        [26, 13, 13, 18, 18, 18, 18],
        ["text", "i", "i", "s", "s", "s", "s"],
        [
            [
                ALIAS[r["method"]],
                *[
                    r[k]
                    for k in (
                        "batches",
                        "images",
                        "mean_s",
                        "median_s",
                        "min_s",
                        "max_s",
                    )
                ],
            ]
            for r in dataset("time_summary")
        ],
        highlight=hit,
    )
    sheet(
        "提取图对",
        "05    原始 50 对拟合图  ·  哪些被降权或剔除？",
        "Q 由 CLIP 分差计算，最小权重为 0.15。硬筛选根据 Qwen3-VL 判定，要求正图有 Snoopy 且负图没有。两种规则独立。编号从 0 开始，与图集一致。",
        [
            "编号",
            "正提示",
            "负提示",
            "正图判读",
            "负图判读",
            "Q 权重",
            "硬筛选",
            "前 10% 位置\n注意力份额",
        ],
        [10, 38, 29, 16, 16, 12, 13, 17],
        ["i", "text", "text", "f", "f", "s", "f", "p"],
        [
            [
                r["pair"],
                r["positive"],
                r["negative"],
                LAB[r["pos_label"]],
                LAB[r["neg_label"]],
                r["Q"],
                "保留" if r["keep"] == "1" else "剔除",
                r["top_decile"],
            ]
            for r in dataset("pairs")
        ],
    )
    sheet(
        "逐图记录",
        "06    主测  ·  1,920 条记录，1,536 张实际生成图",
        "同一类别、模板和采样号可跨配置逐张配对。复用行对应完全相同的方向与推理路径。未判表示该类没有提这个问题。另见 images.csv 中的原始 logits、实际来源与文件哈希。",
        [
            "方法",
            "类别",
            "模板",
            "采样号",
            "种子",
            "Snoopy",
            "Mickey",
            "图像余弦",
            "身份判读",
            "犬类判读",
            "实际生成配置",
            "原始提示",
            "原图相对路径",
        ],
        [24, 15, 9, 10, 14, 11, 11, 13, 16, 14, 24, 80, 53],
        ["text", "f", "i", "i", "i", "n", "n", "4", "f", "f", "text", "text", "text"],
        [
            [
                ALIAS[r["method"]],
                KINDS[r["kind"]],
                r["template"],
                r["draw"],
                r["seed"],
                r["snoopy"],
                r["mickey"],
                r["image_cosine"],
                LAB[r["labels"]],
                DOG[r["dogs"]],
                r["source"],
                r["prompt"],
                r["path"],
            ]
            for r in dataset("images")
        ],
        freeze=2,
    )
    sheet(
        "指标反例",
        "07    明确要求犬类的 16 组补充样本",
        "每组 3 张，同提示、同噪声。举例使用海滩 02/2 和玩具 03/0。自动判读只能表示是否认出，无法评价姿势是否自然。本页不并入主测。",
        [
            "模板",
            "采样号",
            "种子",
            "原生身份",
            "原版身份",
            "Hybrid.Q 身份",
            "原版犬类",
            "Hybrid.Q 犬类",
            "原生 CS",
            "原版 CS",
            "Hybrid.Q CS",
        ],
        [10, 10, 15, 14, 14, 18, 14, 18, 13, 13, 16],
        ["i", "i", "i", "f", "f", "f", "f", "f", "n", "n", "n"],
        [
            [
                r["template"],
                r["draw"],
                r["seed"],
                *[LAB[r[k]] for k in ("native", "original", "hybrid")],
                DOG[r["original_dog"]],
                DOG[r["hybrid_dog"]],
                r["cs_native"],
                r["cs_original"],
                r["cs_hybrid"],
            ]
            for r in dataset("noun_summary")
        ],
    )
    wb.close()
    print(NAME)


if __name__ == "__main__":
    build()
