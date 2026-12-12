"""Package the course report and audit trail, preserving original trace arrays."""
import csv
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "results/flux_ablation"
RAW = Path(os.environ.get("FLUX_RAW", ROOT.parent / "CASteer" / PREFIX))
SD_RAW = Path(os.environ.get("SD_COURSE_RAW", ROOT.parent / "CASteer/results/sd_course"))
OUTPUT = ROOT / "docs/CASteer_plus_final_zh_2026-12-12.zip"
INTRO = """# CASteer+ 课程项目

第一次了解概念擦除的读者可以先看 [课堂投影 PDF](docs/CASteer_plus_slides_zh.pdf)，再查阅 [完整报告 PDF](docs/CASteer_plus_final_zh.pdf)。正文 PDF 内嵌了 SD 表格和同框样例。部分 FLUX 来源链接指向 GitHub，离线阅读可从 [Markdown 正文](docs/CASteer_plus_final_zh.md) 打开相对路径。

| 目的 | 推荐文件 |
|:---|:---|
| 课堂汇报 | [PowerPoint](docs/CASteer_plus_slides_zh.pptx) · [逐页讲稿](docs/CASteer_plus_speaker_zh.md) |
| 打印或自学 | [23 页报告](docs/CASteer_plus_final_zh.pdf) · [大图](docs/flux_final/figures) |
| SD 小测 | [交互配对图集](docs/CASteer_plus_SD_gallery_zh.html) · [Excel 数据表](docs/CASteer_plus_SD_results_zh.xlsx) · [结果说明](results/sd_course/README.md) · [复核命令](reproduction/sd_course/README.md) |
| 开场码头原图 | [原生](results/flux_ablation/test/base/00/mixed/1.png) · [均匀投影](results/flux_ablation/test/uniform.off/00/mixed/1.png) · [最终版](results/flux_ablation/test/map.hybrid.Q/00/mixed/1.png) |
| 泥龟拟合图对 | [正提示](results/flux_ablation/fit_images/35-pos.jpg) · [负提示](results/flux_ablation/fit_images/35-neg.jpg) |
| 核对实验 | [身份统计](docs/flux_final/data/full_counts.csv) · [犬类统计](docs/flux_final/data/dog_counts.csv) · [同卡计时](docs/flux_final/data/timing.csv) · [脚本与命令](reproduction/flux_analysis/README.md) |

主讲 15 页，约 12 分钟，另附 6 页答疑。演示文稿建议使用 Noto Sans CJK SC 字体。未安装字体时可直接展示投影 PDF。

FLUX 部分保留 24,000 条正式测试图像记录、16,000 条身份判读、8,000 条犬类判读、开发集回放与精选原图。文件 images.csv 中的 file 列记录原始实验树的位置。本包没有收录全量 PNG、模型权重和 FLUX 的 Inception 特征。身份结果以 full_counts.csv 的全量判读为准，历史 summary.csv 中的身份字段来自早期抽查。

SD 部分包括 1,920 条主测记录、两组单列的诊断实验、复算特征和报告选用的原始图片。双击配对图集即可离线浏览 1,748 张预览。左、右方向键切换样本。

在解压根目录运行 python -m reproduction.flux_analysis.verify_course 可用本地记录复核主要结果。生成实验的代码见 [CASteer_plus](https://github.com/jurky123/CASteer_plus)。
"""


def files():
    for glob in (
        "docs/CASteer_plus_SD_gallery_zh.html", "docs/CASteer_plus_SD_results_zh.xlsx",
        "docs/CASteer_plus_final_zh.md", "docs/CASteer_plus_final_zh.pdf",
        "docs/CASteer_plus_slides_zh.pptx", "docs/CASteer_plus_slides_zh.pdf",
        "docs/CASteer_plus_speaker_zh.md", "docs/flux_final/data/*.csv",
        "docs/flux_final/figures/*.jpg", "docs/flux_final/figures/*.png",
        "reproduction/flux_analysis/README.md", "reproduction/flux_analysis/*.py",
        "results/sd_course/*.csv", "results/sd_course/*.json", "results/sd_course/README.md",
        "reproduction/sd_course/*.py", "reproduction/sd_course/gallery.html", "reproduction/sd_course/README.md",
        "results/scale/flux/scores.tsv", "results/scale/flux/per_image.tsv",
        "results/acceptance/schnell/audit.json", f"{PREFIX}/fit.json",
        f"{PREFIX}/selection1.json", f"{PREFIX}/gate_screen/dev.csv",
        f"{PREFIX}/gate_screen/dev_images.csv", f"{PREFIX}/gate_screen/protocol.txt",
        f"{PREFIX}/hybrid/scores.csv", f"{PREFIX}/hybrid/branch_audit.json",
        f"{PREFIX}/hybrid_full/freeze.json", f"{PREFIX}/hybrid_full/*.csv",
    ):
        entries = list(ROOT.glob(glob))
        if not entries:
            raise FileNotFoundError(glob)
        for p in entries:
            yield p.relative_to(ROOT).as_posix(), p
    for rel in (
        "final_analysis/trace.csv", "final_analysis/fit_maps.npy",
        "final_analysis/gate_maps.npz", "final_analysis/fitting.json",
        "final_analysis/fit_concentration.json", "fit_images/35-pos.jpg",
        "fit_images/35-neg.jpg", "test/base/00/mixed/1.png",
        "test/uniform.off/00/mixed/1.png", "test/map.hybrid.Q/00/mixed/1.png",
    ):
        name = f"{PREFIX}/{rel}"
        yield name, (ROOT / name if (ROOT / name).is_file() else RAW / rel)


    with (ROOT / "results/sd_course/figure_sources.csv").open() as f:
        sources = [(row["directory"],row["path"]) for row in csv.DictReader(f)]
    sources.extend([("sd_course", name) for name in ("clip.npy","inception.npz")])
    for folder, path in sources:
        assert folder in ("flux_ablation","sd_course")
        name=f"results/{folder}/{path}"
        if (ROOT / name).is_file():
            yield name, ROOT / name
        else:
            yield name, (RAW if folder=="flux_ablation" else SD_RAW) / path


def build():
    with TemporaryDirectory(dir=OUTPUT.parent) as d:
        tmp = Path(d) / "course.zip"
        sources = dict(files())
        with ZipFile(tmp, "w", compression=ZIP_DEFLATED, compresslevel=7) as out:
            out.writestr("README.md", INTRO)
            for name, src in sorted(sources.items()):
                out.write(src, name)
        with ZipFile(tmp) as archive:
            assert archive.testzip() is None
            assert len(archive.namelist()) == len(sources) + 1
            assert all(archive.read(k) == p.read_bytes() for k,p in sources.items())
        tmp.replace(OUTPUT)
    print(OUTPUT, len(sources) + 1, "files,", OUTPUT.stat().st_size, "bytes")


if __name__ == "__main__":
    build()
