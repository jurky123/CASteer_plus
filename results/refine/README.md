# 多指标优化实验归档

[完整报告](RESULTS.md) · [对照工作簿](多指标改进对照.xlsx?raw=true) · [逐组预览](previews/README.md) · [逐图盲读](blind/summary.tsv) · [运行步骤](../../reproduction/refine/README.md)

| 内容 | 文件 |
|---|---|
| 官方模板的各项差值 | [与三个基线分别比较](all_objectives.tsv) |
| SD 和 FLUX 的四类 FID、CLIP 与耗时 | [SD](confirm/all_fid.tsv) · [FLUX](flux/confirm/all_fid.tsv) |
| 全新模板与噪声的独立 SD 结果 | [五组方法](fresh/original_scores/scores.tsv) · [逐图数据](fresh/original_scores/per_image.tsv) · [配对区间](fresh/original_scores/intervals.tsv) |
| 按阶段清点的评测规模、图像复用与速度 | [样本数](sample_counts.tsv) · [每批十张耗时](timing.tsv) |
| 每方法 100 张配对预览及原图路径映射 | [预览索引](previews/README.md) · [路径清单](previews/index.tsv) |

原始分辨率为 512×512。仓库提供 320×320 的单张预览和联系表，逐图数据中的原图路径对应本地生成目录。每种方法使用相同的预览模板和噪声编号。
