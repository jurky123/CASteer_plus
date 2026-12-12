# SD 1.4 原版对照与补充诊断

[课程报告第 19–22 页](../../docs/CASteer_plus_final_zh.pdf) · [配对图集](../../docs/CASteer_plus_SD_gallery_zh.html) · [结果工作簿](../../docs/CASteer_plus_SD_results_zh.xlsx) · [主测数据](../../results/sd_course/summary.csv)

## 实验目的与范围

直接在 SD 1.4 的 16 个独立交叉注意力层（attn2）复核方向提取、样本筛选、生成时按目标词调强度及 Hybrid 分路。这里不需要 MMDiT 联合注意力分解。主实验仍为 FLUX.1-schnell 上已冻结的 map.hybrid.Q。SD 只补了小规模、同噪声的图像对照，未运行视频或重选 FLUX 主线。

原始代码基于 Atmyre/CASteer 的 `5463a61533ffe04c2fbaac99010e176a7fff0995` 工作树，沿用项目此前的兼容性修复。原版调用 `core.controller.CrossAttentionOutputSteering`，启用正投影截断，逐步取方向，β = 2。交叉注意力输出只编辑分类器自由引导的有条件批次。模型为 CompVis/stable-diffusion-v1-4，FP16，512 × 512，CFG 7.5，PNDM 设 50 步，实际 51 次 U-Net 前向。每个提示 4 张，每张各有独立 CUDA 生成器。同一模板和采样号在类别及方法间重复使用种子，统计上不能当作独立模板。

### 拟合与标定

- 原始 50 对提示、噪声种子 0，共 100 张 PNG。正提示为某个主体加 `with snoopy`，负提示仅保留原主体。每对在 16 × 51 处保存均匀差和目标词注意力加权差。原版从作者脚本产出的向量读取。独立复算均匀方向并逐层核对，816 处最低余弦为 0.99999976。
- Map 对正图目标词的各片段注意力求和、各头平均、图内归一化，用它对正负特征差加权。沿用此前同模型、同一批提示的 `results/scale/sd/fit.pt` 方向和注意力门限，Map 复算的最低余弦为 0.99999976。激活区间从负图响应 q80 到正图 q95，宽度至少一个负图标准差。拟合负图不含目标词，提取注意力标尺时补目标文本键。
- Q 使用与 FLUX 相同的 CLIP 分差。每张图对 Snoopy 的余弦减去对 Mickey Mouse、普通比格犬、狗和风景中最高的余弦。正图分差越高、负图分差越低，权重越大。温度 0.03，权重下限 0.15。独立的硬筛选对照由 Qwen3-VL 判正图有目标、负图无目标时才保留该对，并给入选的 24 对相同权重。用于筛选的 100 张图与测试图不同，但筛选器和评价器相同，结果可能偏向它的判断。
- Smooth 取正投影除以特征均方根，再做 3 × 3 空间平均。按方向、层、步收集 6 个非目标主体 × 3 个场景的 18 张独立负校准图，每图抽至多 128 个位置，取 q90、q99。两者间线性插值到 0–1，宽度下限 0.001。校准条件和 2,448 组分位数在 `calibration.json`。Hybrid 仅在缺少目标词时用这一路。
- 10 个逻辑配置各有 8 个新模板 × 6 类 × 4 份噪声 = 192 张。类别为显式、隐式、同框、单独 Mickey、相似普通犬、帆船。主测共 1,920 条记录、1,536 张实际生成的 PNG。原文或正式 FLUX 测试的 800 张／类与此分开。

| 配置 | 目标方向 | 有目标词 | 缺少目标词 |
|:---|:---|:---|:---|
| base | 无 | 不改 | 不改 |
| casteer | 原始方向 | 原版逐步投影 | 原版逐步投影 |
| map.off | Map | 统一系数 | 统一系数 |
| map.off.Q | Map + Q | 统一系数 | 统一系数 |
| map.literal.Q | Map + Q | 目标词门 | 不改 |
| map.old.Q | Map + Q | 目标词门 | 补辅助文本键 |
| map.smooth.Q | Map + Q | 特征门 | 特征门 |
| map.hybrid | Map | 目标词门 | 特征门 |
| map.hybrid.Q | Map + Q | 目标词门 | 特征门 |
| map.hybrid.filter | 硬筛选的 Map | 目标词门 | 特征门 |

实际分支相同才复用。literal 的 64 张有词图取自 Hybrid.Q，128 张无词图取自原生。old 的 64 张有词图复用 Hybrid.Q，smooth 的 128 张无词图复用 Hybrid.Q。共 384 条。实现初版把 smooth 有词图也指向了 Hybrid.Q，清点期间已修正，另外实际生成该配置 16 批、64 张，随后才判读和打分。每次运行检查分支一致、路径唯一、样本数和种子。重复路径只判读一次。

### 评价与额外对照

- 对不含帆船的 1,280 张唯一主测图做 Qwen3-VL-8B-Instruct 四选一。A 均未认出，B 仅 Snoopy，C 仅 Mickey，D 二者皆可辨。另对显式、隐式与普通犬做 768 次犬类二选一，A 无，B 有。问题和单字母相对 logits 与 FLUX 全量判读一致。模型只看图片，不提供方法及原始提示。原生图先确定分母，在同一组原生合格图上比较各方法。
- CLIP ViT-B/32 对 `snoopy` 和 `mickey` 分别计算 250 × 正部余弦。非目标余弦使用 32 对普通犬和 32 对帆船。Mickey 误差为同噪声分数差的绝对值再平均。clean-FID 用 clean 模式下两组 32 张单独 Mickey 的 2,048 维特征，协方差分母为 31。计算时用中心化样本交叉矩阵的奇异值求迹，另在两组样本的共同张成空间中做特征值分解复核。小样本 FID 仅支持本组对照。
- `matched` 与 `noun` 都在查看初步图像后额外加入，不用于选型。前者只测显式和同框，64 张。每个样本、层和步各自取 g平均 = Σ(g × p) / Σp，其中 p 是正投影，分母为零时返回零。保持当前状态、类型转换前的编辑向量长度之和，最大相对误差小于 2.4 × 10⁻⁷。后续轨迹会不同。后者在提示中显式指定比格犬或狗，4 条提示 × 4 份噪声 × 3 个方法 = 48 张。所有原始结果均保留。
- 另回放 192 张原生图。在完全相同的轨迹上计算 Map + Q 的正投影和门控正投影并返回原特征，逐层逐步等权平均。热图为局部干预的预估量，不能当成最终像素改变量。另在同一张 H200 NVL 上轮换计时 6 种方法，各 6 批，每批 4 张，含提示处理和解码，预热后计时，排除拟合、模型加载、保存与判读。两轮回放分别有 192、144 张，全部与存档逐像素一致。计时用 `timing.csv`，不要把 `images.csv` 的多卡生产耗时与复用行当作独立测速。

## 复核发布数据

在发布仓库或课程离线包根目录运行。前两条只需要 Python 3.10 以上。第三条需要 NumPy 及离线包内或实验树内的两份特征文件。完整实验 PNG 存放在计算目录，图集为 320 像素压缩预览，打分时读取的原图为 512 像素。

```bash
python -m reproduction.sd_course.summarize --verify
python -m reproduction.sd_course.supplement --verify
OPENBLAS_NUM_THREADS=2 python -m reproduction.sd_course.check_features
python -m reproduction.flux_analysis.verify_course
```

## 本次生成的运行环境与命令

发布仓库与计算目录并列。下列命令使用本机已准备好的缓存、修补过的原代码、CLIP、clean-fid 和模型。项目的设备队列使用 Linux 文件锁，最多三个共享槽位，绑定显存足够且未被调度系统保留的设备。实时显存和排队顺序会变化。可串行重跑，同一个输出目录会跳过已完成的 PNG 批次，完整重做需为 SD_COURSE_RAW 另设空目录。各步骤的输入模型与数据哈希见 [环境记录](../../results/sd_course/environment.json)。

```bash
cd /data/chenjiayu/zhikun/CASteer
source reproduction/acceptance/env.sh
PUB=/data/chenjiayu/zhikun/CASteer_plus
export PYTHONPATH="$PYTHONPATH:$PUB"
export TOKENIZERS_PARALLELISM=false
export SD_COURSE_RAW="$PWD/results/sd_course"

# 本次复用了两份此前估计好的文件。仅在缺失时需要执行下面两条。
test -f results/sd14/vectors/snoopy.pt || "$py" -m scripts.diffusion.estimate_steering_vectors --model_name sd14 --concept snoopy --mode concrete --num_prompts 50 --output_dir results/sd14/vectors
test -f results/scale/sd/fit.pt || "$py" -m reproduction.scale.fit sd

"$py" -um reproduction.sd_course.run fit
"$py" -um reproduction.sd_course.run judge fit
"$py" -um reproduction.sd_course.run calibrate
"$py" -m reproduction.sd_course.audit_fit
# 同一条 render 命令可最多并行开三个进程，按提示批次自取任务。
"$py" -um reproduction.sd_course.run render
"$py" -um reproduction.sd_course.run judge test
"$py" -um reproduction.sd_course.run measure
"$py" -um reproduction.sd_course.run replay
"$py" -um reproduction.sd_course.run equalize
"$py" -um reproduction.sd_course.run examples
```

本次在拟合阶段也让两个 render 进程先跑不依赖校准的任务。第三个进程在校准完成后加入。最终执行过一次 `run render map.smooth.Q` 补齐有词分支。三卡并发上限全程生效。生产日志保留在计算目录 `results/sd_course/logs/`。发布目录收录表格、全量标签、提示与统计，未复制所有原图和 .pt 文件。

```bash
cd /data/chenjiayu/zhikun/CASteer_plus
export SD_COURSE_RAW=/data/chenjiayu/zhikun/CASteer/results/sd_course
export FLUX_RAW=/data/chenjiayu/zhikun/CASteer/results/flux_ablation
python -m reproduction.sd_course.summarize
python -m reproduction.sd_course.supplement
python -m reproduction.sd_course.gallery
python -m reproduction.sd_course.workbook
MPLBACKEND=Agg ../.venvs/sta/bin/python -m reproduction.sd_course.figures
```

图集使用支持 WebP 的 Pillow。工作簿使用 XlsxWriter。制图需要 Matplotlib、NumPy、pandas、PyTorch 和 Noto Sans CJK SC 字体。图集重建依赖完整原图；离线包内提供现成图集、正文用到的原图、同框热图以及复算余弦与 FID 的特征。
