"""Figures for the course report. Use unmodified, matched renders and saved labels."""
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.patches import FancyArrowPatch
from reproduction.flux_analysis.figures import (
    FIG, INK, SLATE, TEAL, ORANGE, BLUE, save, show, table
)
from reproduction.flux_analysis.summarize import RAW, SRC, FINAL


def opening():
    """Same illustrative case as the first row in the paired gallery."""
    scores = pd.read_csv(SRC / "hybrid_full/images.csv")
    labels = table("vlm_labels")

    def select(df):
        d = df[(df.kind == "mixed") & (df.template == 0) & (df.draw == 1)]
        return d.set_index("method")

    scores, labels = select(scores), select(labels)
    fig, axes = plt.subplots(1, 3, figsize=(7.7, 3.15))
    fig.subplots_adjust(left=.005, right=.995, top=.886, bottom=.125, wspace=.048)
    for ax, (method, title, label, color) in zip(axes, [
        ("base", "原生模型 · 两个角色都在", "D", INK),
        ("uniform.off", "均匀投影 · 两个都没认出", "A", ORANGE),
        (FINAL, "最终版 · 只认出 Mickey", "C", TEAL),
    ]):
        assert labels.at[method, "label"] == label
        source = RAW / "test" / method / "00/mixed/1.png"
        assert scores.at[method, "file"].endswith(str(source.relative_to(RAW)))
        show(ax, source)
        ax.set_title(title, color=color, loc="center", fontsize=10.2, pad=7)
        score = scores.at[method, "snoopy_clip"]
        ax.text(.5, -.098, f"Snoopy 图文相似度  {score:.2f}", ha="center",
                transform=ax.transAxes, fontsize=9.6, color=color)
    save(fig, "opening", True)


def pair_and_projection():
    """The right panel is a numerical illustration, not a fitted representation."""
    fig = plt.figure(figsize=(7.7, 2.72))
    for i, (sign, title, desc) in enumerate([
        ("pos", "正提示 · 泥龟和史努比", "mud turtle with snoopy"),
        ("neg", "负提示 · 泥龟", "mud turtle"),
    ]):
        ax = fig.add_axes([.004 + .286*i, .146, .276, .755])
        show(ax, RAW / "fit_images" / f"35-{sign}.jpg")
        ax.set_title(title, fontsize=9.8, loc="center", pad=5)
        ax.text(.5, -.12, desc, transform=ax.transAxes, ha="center",
                fontsize=9, color=SLATE)
    ax = fig.add_axes([.599, .144, .39, .748])
    ax.set(xlim=(-3.35, 3.35), ylim=(-.24, 3.58))
    ax.set_axis_off()
    ax.set_title("二维示意 · 只改水平方向", fontsize=10.0, loc="center", pad=6)
    for origin, tip in [((-3.1, 0), (3.12, 0)), ((0, -.16), (0, 3.35))]:
        ax.annotate("", tip, origin, arrowprops={"arrowstyle": "->", "color": SLATE, "lw": .95})
    ax.text(0, -.33, "目标方向 u 沿横轴向右", fontsize=9.1, color=SLATE, ha="center", va="top")
    ax.plot([-2, 2], [2, 2], ls="--", lw=.9, color=SLATE)
    for x, color in [(2, BLUE), (-2, TEAL)]:
        ax.annotate("", (x, 2), (0, 0), arrowprops={"arrowstyle": "-|>", "lw": 2.2, "color": color})
        ax.text(x, 2.36, f"({x}, 2)", ha="center", color=color, fontsize=9.4)
        ax.text(x, 2.94, "原特征" if x > 0 else "调整后", ha="center",
                color=color, fontsize=9.7, weight="bold")
    ax.add_patch(FancyArrowPatch((1.82, 2), (-1.82, 2), color=ORANGE, arrowstyle="-|>",
                                 lw=1.45, mutation_scale=10))
    ax.text(0, 1.52, "减去 (4, 0)", fontsize=8.85, color=ORANGE, ha="center",
            bbox={"edgecolor": "none", "facecolor": "white", "pad": 1.3})
    save(fig, "pair_projection", True)


def denominator():
    counts = table("full_counts").set_index(["method", "metric"])
    joint = counts.loc[(FINAL, "joint")]
    n = int(joint.denominator)
    k = int(joint.numerator)
    total = len(table("vlm_labels").query("method == 'base' and kind == 'mixed'"))
    assert (total, n, k) == (800, 744, 700)
    fig = plt.figure(figsize=(7.7, 1.59))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set(xlim=(0, 3), ylim=(0, 1))
    ax.axis("off")
    for i, (number, desc, note, color) in enumerate([
        (total, "向原生模型请求同框", "80 个模板，每个 10 张", INK),
        (n, "原生图中两个角色可辨", f"排除 {total-n} 张未满足条件的图", BLUE),
        (k, "编辑后仅识别到 Mickey", f"另有 {n-k} 张未同时满足两项要求", TEAL),
    ]):
        x = i + .50
        ax.text(x, .764, str(number), color=color, fontsize=24, weight="bold",
                va="center", ha="center")
        ax.text(x, .416, desc, fontsize=10.05, color=color, weight="bold",
                va="center", ha="center")
        ax.text(x, .15, note, fontsize=8.7, color=SLATE, va="center", ha="center")
        if i < 2:
            ax.annotate("", xy=(x+.71, .744), xytext=(x+.29, .744),
                        arrowprops={"arrowstyle": "-|>", "color": SLATE, "lw": 1.45})
    save(fig, "denominator")


if __name__ == "__main__":
    FIG.mkdir(exist_ok=True, parents=True)
    opening()
    pair_and_projection()
    denominator()
