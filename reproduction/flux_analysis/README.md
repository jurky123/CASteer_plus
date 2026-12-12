# FLUX 主实验与 SD 补充分析

[报告正文](../../docs/CASteer_plus_final_zh.md) · [PDF](../../docs/CASteer_plus_final_zh.pdf) · [复算表](../../docs/flux_final/data) · [图件](../../docs/flux_final/figures)

本次固定 map.hybrid.Q，沿用原框架的 50 对拟合图、96 张开发图和每配置 4,800 张测试图。原始实验与本轮分析共享同一套图像索引。正文中的历史对照来自 results/scale/flux，分解审计来自 results/acceptance/schnell。主表来自 results/flux_ablation/hybrid_full。

## 课堂材料与离线复核

[可编辑幻灯片](../../docs/CASteer_plus_slides_zh.pptx) · [投影 PDF](../../docs/CASteer_plus_slides_zh.pdf) · [带时长的讲稿](../../docs/CASteer_plus_speaker_zh.md)

课程报告第 1–4 页介绍任务和指标，第 5–10 页说明原始 CASteer 与三项改进，第 11–18 页展示 FLUX 消融、正式对照及失败分析，第 19–22 页对照 SD 原版并讨论指标反例，第 23 页总结证据边界。演示文稿包含 15 页主讲和 6 页备答。另见 [SD 脚本与复核说明](../sd_course/README.md)、[逐图对照](../../docs/CASteer_plus_SD_gallery_zh.html)和[结果表](../../docs/CASteer_plus_SD_results_zh.xlsx)。正式测试的身份判读使用 `docs/flux_final/data/full_counts.csv`。早期 `hybrid_full/summary.csv` 中的身份比例来自抽查，课程报告只使用该表的连续指标和原有 FID。

在发布仓库或离线包根目录运行以下命令。第一条只需要 Python 3.10 或更高版本的标准库。它会通过原始标签确定分母，复算身份、犬类、图文分数和同卡耗时，核对文中关键结果，并检查相对链接、讲稿和 PowerPoint 备注。

```bash
python -m reproduction.flux_analysis.verify_course
python -m pip install markdown-it-py beautifulsoup4 pymupdf python-pptx Pillow
python -m reproduction.flux_analysis.render_report
python -m reproduction.flux_analysis.course_slides
libreoffice --headless --convert-to pdf:impress_pdf_Export --outdir docs docs/CASteer_plus_slides_zh.pptx
python -m reproduction.flux_analysis.verify_course --pdf
```

渲染正文还需要 Chrome 或 Chromium。建议安装 Noto Sans CJK SC 字体。PowerPoint 的标题、说明、表格和备注都能直接编辑，原始对照图和统计图以图片嵌入。讲稿与 PowerPoint 备注由 `course_slides.py` 同步生成。若直接编辑演示文件，请另存一份，避免脚本覆盖手工修改。

离线包提供正文所用的图件和统计表，也包含重画开场与手算示例所用的原图。在解压目录设置 `export FLUX_RAW="$PWD/results/flux_ablation" SD_COURSE_RAW="$PWD/results/sd_course"` 后，可用下文的制图环境运行 `python -m reproduction.flux_analysis.course_figures`。重跑全部图像判读或重算 Inception 特征需要完整实验树与模型权重。

用 `python -m reproduction.flux_analysis.package_course` 重建离线包。该命令优先使用解压目录内的图件与数据，缺失的原始样本和特征从 `FLUX_RAW` 与 `SD_COURSE_RAW` 指向的计算目录读取。SD 图件使用 `python -m reproduction.sd_course.figures` 重画。

## 实验机复算

在包含原始 PNG、features.pt、fit.pt、fit_images 与 fid_*.npy 的 CASteer 实验目录运行。使用原有 FLUX.1-schnell、Qwen3-VL-8B-Instruct、CLIP ViT-B/32 缓存及 reproduction/acceptance/env.sh 指定的离线 Python 环境。发布仓库与实验树为同级目录。以下命令可单独调用，调度脚本复用已有设备锁和最多三卡的限制。

```bash
cd /data/chenjiayu/zhikun/CASteer
source reproduction/acceptance/env.sh
export PYTHONPATH="$PYTHONPATH:/data/chenjiayu/zhikun/CASteer_plus"
"$py" -um reproduction.flux_analysis.queue
"$py" -um reproduction.flux_analysis.queue --dogs
"$py" -um reproduction.flux_analysis.trace
"$py" -um reproduction.flux_analysis.timing
```

queue 对固定图像分批判读，将每个模板的原始 logits 写到 results/flux_ablation/final_analysis。若已有成功标记会跳过相应任务。trace 在每层读取联合与文本 softmax 的对数分母，按头乘上文本注意力权重后求更新范数。trace.csv 保存 96 × 228 个样本记录。gate_maps.npz 与 fit_maps.npy 保存可视化矩阵。timing 在同卡预热、轮换执行顺序后测量 96 个批次，每批 10 张，只记录耗时和辅助前向数。

在发布仓库根目录用模块形式导出结果，避免同名脚本遮蔽 Python 标准库。可通过 FLUX_RAW 指向其他包含全量实验数据的 flux_ablation 目录。

```bash
cd /data/chenjiayu/zhikun/CASteer_plus
export FLUX_RAW=/data/chenjiayu/zhikun/CASteer/results/flux_ablation
export OPENBLAS_NUM_THREADS=3 OMP_NUM_THREADS=3 MPLBACKEND=Agg
../.venvs/sta/bin/python -m reproduction.flux_analysis.summarize
../.venvs/sta/bin/python -m reproduction.flux_analysis.additional
../.venvs/sta/bin/python -m reproduction.flux_analysis.figures
../.venvs/sta/bin/python -m reproduction.flux_analysis.method_figure
../.venvs/sta/bin/python -m reproduction.flux_analysis.course_figures
../.venvs/sta/bin/python -m reproduction.flux_analysis.render_report
```

制图依赖 NumPy、pandas、Torch、Pillow、Matplotlib 和 Noto Sans CJK，PDF 从保留在 docs 的中文 Markdown 通过 markdown-it-py、Beautiful Soup、PyMuPDF 和无头 Chrome 渲染。最后一条可仅用正文和图件重新排版。外部基准或权重不随轻量报告包分发。

## 复核口径

- vlm_labels.csv 共 16,000 行。A、B、C、D 列是四个候选的原始 logit，依次对应都没有、只有 Snoopy、只有 Mickey、两者都在。batch_disagreements.csv 仅有表头，表示与初始 400 项固定抽查一致。dog_labels.csv 另含 8,000 次判读，A 和 B 表示无狗与有狗。问题原文保存在 queue.py。
- full_counts.csv 的 A 至 D 是在每个条件分母中的计数。entity_differences.csv 比较最终版与每个对照，final_only、ref_only 分别是事件仅在对应一方发生的配对数。残存事件越少越好。比率均按原生条件筛选，分母不使用编辑后的标签。
- by_prompt.csv 的偏差、MAE、RMSE、分位数由逐图 Mickey CLIP 差值计算。余弦只在预先定义的三个保留类别上计算。历史对照与最终测试的配对差分别见 historical_effects.csv 和 paired_effects.csv。模板配对区间按模板重采样 10,000 次，种子 20261212，所有配置共用重采样索引。
- KID 使用全部 800 张 clean-FID Inception 特征以及三次多项式核 (1 + x·y / 2048)³。同组去掉对角项。kid_standard 对跨组取全均值，kid_excluding_matched 排除同一模板同一噪声的跨组对角项。特征提取按文件名排序，所有方法共用编号。小样本估计可为负。
- activation.csv 中 active 表示门值大于零，edited 表示实际更新范数大于零。weak、strong 是相应门值区间的范数之和除以全类总范数。layer_means.csv 每层每步按 16 张图取均值，sum_norm 在空间上求和。图 14 再除以 1,024。图 5 和图 12 先在同一坐标上平均 228 张图，再使用统一线性色标。
- 图 11 的选择依次为原生双角色且均匀移植失败、最终版成功，原生隐式目标与旧门均判有目标、最终版判无，原生双角色且最终版仍判双角色，原生双角色且最终版均未认出，以及原生与最终版均判有隐式目标。各组按模板与噪声序号取第一例。图 9 展示第一例隐式身份消失且未判到狗以及第二例身份残存。

- 图 1 取图 11 第一行的原生、均匀投影和最终版，分数直接读自 images.csv。图 2 由全量判读复算。图 3 左侧取拟合样本 35 的两张原图，右侧是帮助理解投影的二维数值例子。
