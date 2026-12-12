"""Course illustrations with matched unretouched images, individual scores and shared scales."""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from reproduction.flux_analysis.figures import (
    BLUE,
    FIG,
    INK,
    ORANGE,
    SLATE,
    TEAL,
    save,
    show,
)

from .summarize import RAW, ROOT, write
from .supplement import dataset

FLUX = Path(os.environ.get("FLUX_RAW", ROOT.parent / "CASteer/results/flux_ablation"))
MAIN = {
    (r["method"], r["kind"], int(r["template"]), int(r["draw"])): r
    for r in dataset("images") + dataset("matched")
}
NOUN = {(r["method"], int(r["template"]), int(r["draw"])): r for r in dataset("noun")}
SOURCES = set()
FINAL = "map.hybrid.Q"
FILT = "map.hybrid.filter"
TITLES = {
    "base": "原生 SD",
    "casteer": "原版 CASteer",
    "map.off.Q": "Map + Q，无门",
    "map.matched.Q": "匹配总量的统一门",
    FINAL: "Hybrid.Q",
    FILT: "Hybrid 硬筛选",
    "map.old.Q": "旧门 + Q",
    "map.hybrid": "Hybrid",
}
COLORS = {
    "base": INK,
    "casteer": ORANGE,
    "map.off.Q": ORANGE,
    FINAL: TEAL,
    "map.matched.Q": BLUE,
    FILT: BLUE,
}


def src(p):
    root, folder = (RAW, "sd_course") if RAW in p.parents else (FLUX, "flux_ablation")
    SOURCES.add((folder, str(p.relative_to(root))))
    return p


def spatial():
    fig, axs = plt.subplots(1, 3, figsize=(7.7, 2.76))
    fig.subplots_adjust(left=0.005, right=0.995, top=0.856, bottom=0.025, wspace=0.042)
    for ax, (method, title, color) in zip(
        axs,
        [
            ("base", "原生 FLUX", INK),
            ("map.off", "Map，统一系数", ORANGE),
            ("map.hybrid", "Map，按目标词定位", TEAL),
        ],
        strict=True,
    ):
        p = FLUX / "dev" / method / "02/mixed/0.png"
        show(ax, src(p))
        ax.set_title(title, loc="center", color=color, pad=6, fontsize=10.6)
    save(fig, "position", True)


def reviewers():
    pairs = dataset("pairs")
    fig, axs = plt.subplots(1, 4, figsize=(7.7, 2.60))
    fig.subplots_adjust(left=0.004, right=0.996, top=0.848, bottom=0.158, wspace=0.048)
    for ax, i, desc in zip(
        axs, [14, 35, 32, 6], ["靛蓝彩鹀", "泥龟", "尾蛙", "黄貂鱼"], strict=True
    ):
        show(ax, src(RAW / "pairs" / f"{i:02}-pos.png"))
        r = pairs[i]
        ax.set_title(f"{i:02d}  {desc}", loc="center", fontsize=9.8, pad=5)
        keep = int(r["keep"])
        ax.text(
            0.5,
            -0.128,
            f"Q = {float(r['Q']):.2f}   " + ("保留" if keep else "剔除"),
            transform=ax.transAxes,
            ha="center",
            color=TEAL if keep else ORANGE,
            fontsize=9.4,
        )
    save(fig, "sd_pairs", True)


def trace(i=1, j=3):
    p = src(RAW / "trace" / f"mixed_{i:02}.npy")
    z = np.load(p)[j]
    fig, axs = plt.subplots(1, 3, figsize=(7.7, 2.72))
    fig.subplots_adjust(left=0.005, right=0.924, top=0.86, bottom=0.02, wspace=0.05)
    show(axs[0], src(RAW / MAIN["base", "mixed", i, j]["path"]))
    axs[0].set_title("原生图 · 同一条轨迹", loc="center", fontsize=9.7, pad=5)
    vmax = float(z[:2].max())
    for n, title in enumerate(["正投影 p", "加门后的正投影 g × p"]):
        ax = axs[n + 1]
        im = ax.imshow(z[n], vmin=0, vmax=vmax, cmap="magma", interpolation="nearest")
        ax.set_axis_off()
        ax.set_title(title, loc="center", fontsize=9.7, pad=5)
    cb = fig.colorbar(im, cax=fig.add_axes([0.942, 0.075, 0.013, 0.735]))
    cb.ax.tick_params(length=0, labelsize=8.2)
    cb.outline.set_visible(False)
    save(fig, "sd_trace", True)


def critique(single):
    sel = [(2, 2), (3, 0)]
    if single:
        sel = sel[:1]
    n = len(sel)
    fig, axs = plt.subplots(
        n, 3, squeeze=False, figsize=(7.7, 3.17 if single else 6.08)
    )
    fig.subplots_adjust(
        left=0.003,
        right=0.997,
        top=0.876 if single else 0.932,
        bottom=0.114 if single else 0.059,
        wspace=0.045,
        hspace=0.207,
    )
    for row, (i, j) in enumerate(sel):
        for ax, m in zip(axs[row], ["base", "casteer", FINAL], strict=True):
            r = NOUN[m, i, j]
            assert r["labels"] == ("B" if m == "base" else "A")
            show(ax, src(RAW / r["path"]))
            if row == 0:
                ax.set_title(
                    TITLES[m], color=COLORS[m], loc="center", fontsize=10.4, pad=6
                )
            ax.text(
                0.5,
                -0.10,
                f"Snoopy 分数  {float(r['snoopy']):.2f}",
                ha="center",
                transform=ax.transAxes,
                fontsize=9.9,
                color=COLORS[m],
            )
    save(fig, "sd_critique_talk" if single else "sd_critique", True)


def gallery(name, indices, methods, labels=None, width=7.7):
    n, c = len(indices), len(methods)
    cell = width / (c + 0.42)
    height = (cell * 1.08) * n + 0.37
    fig, axs = plt.subplots(n, c, squeeze=False, figsize=(width, height))
    fig.subplots_adjust(
        left=0.085,
        right=0.998,
        top=1 - 0.36 / height,
        bottom=0.06 / height,
        wspace=0.035,
        hspace=0.03,
    )
    for row, (k, i, j) in enumerate(indices):
        for col, (ax, m) in enumerate(zip(axs[row], methods, strict=True)):
            r = MAIN[m, k, i, j]
            show(ax, src(RAW / r["path"]))
            if row == 0:
                ax.set_title(
                    TITLES[m],
                    color=COLORS.get(m, BLUE),
                    loc="center",
                    fontsize=9.3 if c <= 4 else 8.5,
                    pad=6,
                )
            if col == 0:
                desc = labels[row] if labels else f"{i:02}/{j}"
                ax.text(
                    -0.078,
                    0.50,
                    desc,
                    transform=ax.transAxes,
                    ha="right",
                    va="center",
                    fontsize=8.7,
                    color=SLATE,
                )
    save(fig, name, True)


if __name__ == "__main__":
    FIG.mkdir(parents=True, exist_ok=True)
    spatial()
    reviewers()
    trace()
    critique(True)
    critique(False)
    gallery(
        "sd_gate",
        [("mixed", 1, 3), ("mixed", 6, 3)],
        ["base", "casteer", "map.matched.Q", FINAL],
    )
    gallery(
        "sd_retain",
        [("retain", 6, 2), ("retain", 4, 3)],
        ["base", "casteer", FINAL, "map.old.Q"],
    )
    allrows = [
        ("mixed", i, j)
        for i in range(8)
        for j in range(4)
        if MAIN["base", "mixed", i, j]["labels"] == "D"
    ]
    assert len(allrows) == 9
    gallery(
        "sd_all_mixed",
        allrows,
        ["base", "casteer", "map.matched.Q", FINAL, FILT],
        width=9.2,
    )
    write(
        "figure_sources.csv", [{"directory": d, "path": p} for d, p in sorted(SOURCES)]
    )
    print(len(SOURCES), "referenced originals")
