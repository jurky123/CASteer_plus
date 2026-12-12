# CASteer Plus · Snoopy 擦除与 Mickey 保留

## 课程项目汇报 · 在 FLUX 中擦除史努比，保留米老鼠

同一段码头同框提示，两种方法的 Snoopy 图文分数只差 0.04 分，只有右图保住了 Mickey。这组对照解释了为什么我们还要分别检查角色身份、画面保真和推理成本。

![原生图、均匀投影与最终版在同一份噪声下的码头同框对照](docs/flux_final/figures/opening.jpg)

| 用途 | 文件 |
|:---|:---|
| 课堂汇报 | [可编辑 PowerPoint，含备注](docs/CASteer_plus_slides_zh.pptx?raw=true) · [投影 PDF](docs/CASteer_plus_slides_zh.pdf) · [约 12 分钟讲稿](docs/CASteer_plus_speaker_zh.md) |
| 详细阅读 | [中文正文](docs/CASteer_plus_final_zh.md) · [带书签的报告 PDF](docs/CASteer_plus_final_zh.pdf) · [完整离线包](docs/CASteer_plus_final_zh_2026-12-12.zip?raw=true) |
| 复核结果 | [同噪声样例](docs/flux_final/figures/paired.jpg) · [判读与统计数据](docs/flux_final/data) · [分析与排版命令](reproduction/flux_analysis/README.md) |

正式测试在 FLUX.1-schnell 上比较 5 种配置，共 24,000 张图。以原生图能认出两个角色的 744 个样本为分母，均匀投影有 471 个只保留 Mickey，最终版 `map.hybrid.Q` 有 **700 个**。在原生可辨的 541 个隐式样本中，最终版残存 **2 个**，有 **467 个**去掉身份且仍能认出狗。上述身份和犬类结果均由 Qwen3-VL 自动判读。

最终版相对旧门的同卡批量生成耗时从 0.432 降为 0.273 秒／图，单独 Mickey 的 clean-FID 从 24.41 升至 36.65，画面分布更偏离原生模型。下方各阶段保留当时的实验记录，早期的 20 例同框和 10 例隐式抽查需与完整判读区分。

## SD 1.4 补测 · 与原版 CASteer 直接比较

原版和 Hybrid.Q 都在显式 31 例、隐式 14 例中实现零身份残存。原生同框里能认出 Mickey 的 28 张，原版保住 2 张，Hybrid.Q 保住 27 张。只有 9 张原生图同时识别到两位角色，联合成功由 0/9 到 7/9。单独 Mickey 的保真仍以旧门更好。

[23 页课程报告](docs/CASteer_plus_final_zh.pdf) · [下载离线配对图集](docs/CASteer_plus_SD_gallery_zh.html?raw=true) · [中文工作簿](docs/CASteer_plus_SD_results_zh.xlsx?raw=true) · [SD 结果与限制](results/sd_course/README.md) · [复算与运行命令](reproduction/sd_course/README.md)

![同一提示下，原版的目标分数更低，右图保留的狗更自然](docs/flux_final/figures/sd_critique_talk.jpg)

图集需要下载后在浏览器中打开。主测、额外匹配总量的统一门及指定犬类的反例分开呈现。保留原始自动判读供逐组复核。

## Hybrid 开发集实验

FLUX.1-schnell 仅编辑跨模态分支。开发集比较显式使用原生注意力、隐式使用平滑特征证据的 Hybrid 及其 Q 质量加权变体。当前候选、生成与选型流程均已移除原生 latent 回混 A。历史结果保留原始配置。

[Hybrid 开发集实测](results/flux_ablation/hybrid/RESULTS.md) · [同框配对图](results/flux_ablation/hybrid/mixed.jpg) · [开发集追加实验协议](reproduction/flux_ablation/PROTOCOL.md)

## 旧门的独立验证与早期抽查

FLUX.1-schnell 小规模消融冻结了前景提取＋原门控（map.old）。在每组 4,800 张的独立测试中，视觉模型抽查原生图中两角色均可辨认的 20 例，map.old 联合成功 20/20，均匀投影为 15/20。单独 Mickey FID 分别为 24.41 和 46.33，每图耗时分别为 1.422 秒和 0.804 秒。

[结果及配对样例](results/flux_ablation/README.md) · [各方法图片预览](results/flux_ablation/previews/README.md)


## 前期实验 · SD 与 FLUX 多指标对照

在官方模板上，每种方法生成显式 Snoopy、隐式 Snoopy、双角色同框、单独 Mickey 四类图像，每类 800 张。SD 1.4 比较了 30 组，FLUX.1-schnell 比较了 12 组，含复用的对照。两个模型都没有方法在全部六项质量指标上同时超过各自的均匀投影基线。

SD 融合门控将单独 Mickey 的 FID 从 100.39 降到 32.33，官方模板上相对原版改善 5/6 项。换用 80 个新模板和新噪声后，同一比较只改善 3/6 项。加入强原生轨迹回混后，独立集单独 Mickey FID 降到 2.67，同框 Snoopy 却从前景加门控的 58.67 升到 60.59。FLUX 完成了官方模板迁移；预设的独立 FLUX 加测条件未触发。

[阶段报告](results/refine/RESULTS.md) · [下载 Excel](results/refine/多指标改进对照.xlsx?raw=true) · [下载数据与预览包](results/refine/多指标实验数据与预览.zip?raw=true) · [42 组配对预览](results/refine/previews/README.md) · [代码与复现协议](reproduction/refine/README.md)

## 第一轮方法对照

在 SD 1.4 和 FLUX.1-schnell 上，我们比较了前景加权提取、图像 token 空间门控、低秩子空间以及联合注意力文本分支干预。两模型分别使用 50 对提示估计方向。显式 Snoopy、隐式描述、单独 Mickey、双角色同框每类各 800 张。SD 的 8 种方法与 FLUX 的 7 种方法共 48,000 张。

[下载 Excel 对照表](results/scale/comparison.xlsx) · [完整结果与配对区间](results/scale/RESULTS.md) · [逐方法看图](previews/README.md) · [复现步骤](docs/reproduce.md)

## 同规模实测

下表 Snoopy 列为整图 CLIP 概念分数，越低表示擦除越强；Mickey FID 为单独 Mickey 提示下相对同模型原生图的 clean-FID，越低表示图像分布更接近原生。同框 Mickey 原生分数在 SD 为 71.54，在 FLUX 为 70.11。

|模型和干预|显式 Snoopy ↓|隐式 Snoopy ↓|同框 Snoopy ↓|同框 Mickey|Mickey FID ↓|预览|
|---|---:|---:|---:|---:|---:|---|
|SD 均匀 rank-1，原方法重跑|48.49|60.19|51.24|57.74|100.39|[100 张](previews/sd/uniform)|
|SD 均匀提取＋推理门控|57.02|68.52|58.21|71.78|38.65|[100 张](previews/sd/adaptive)|
|SD 前景提取＋推理门控|55.77|68.24|57.23|71.67|42.81|[100 张](previews/sd/map_adaptive)|
|SD 前景 rank-3＋投影软阈值＋推理门控|55.73|68.23|57.18|71.90|41.50|[100 张](previews/sd/cal_adaptive)|
|FLUX 完整注意力输出投影，移植基线|64.78|60.65|59.33|68.77|46.34|[100 张](previews/flux/whole)|
|FLUX 仅文本分支，均匀提取|58.91|59.73|56.64|67.47|29.83|[100 张](previews/flux/uniform)|
|FLUX 仅文本分支＋推理门控|66.88|66.64|58.19|69.40|18.35|[100 张](previews/flux/adaptive)|
|FLUX 仅文本分支＋前景提取＋推理门控|61.70|65.95|55.45|69.30|18.68|[100 张](previews/flux/map_adaptive)|

在 FLUX 上，固定推理门控再加入前景提取，显式 Snoopy 下降 5.18 分（模板聚类 95% 区间 −5.84 至 −4.54），同框 Snoopy 下降 2.74 分，同框 Mickey 变化 −0.10 分（−0.33 至 +0.12）。SD 的显式擦除也有增强，但 Mickey FID 从 38.65 升至 42.81。固定前景方向，开启推理门控使 FLUX 隐式 Snoopy 从 59.06 升至 65.95，提示了保留无关内容与擦除隐式描述之间的取舍。[SD 统计](results/scale/sd/contrasts.tsv) · [FLUX 统计](results/scale/flux/contrasts.tsv)

纯视觉实验用 1–5 张参考、空文本反演和无名称图形检查擦除。满深度时，原生仍能解码目标 22/24，参考图干预后各组为 23/24，未获得可靠擦除。另有异码诱饵、净背景和空提示自由生成对照。SD3.5 的联合注意力实验属于小规模验证，每种方法 64 张。[纯视觉结果](results/acceptance/visual/summary.tsv) · [纯视觉预览](previews/visual_sd) · [SD3.5 结果](results/acceptance/sd35/scores.tsv) · [SD3.5 预览](previews/sd35)

## 代码与证据目录

|目录|内容|
|---|---|
|[baseline/upstream](https://github.com/Atmyre/CASteer/tree/135912a555a8606c01f55843c738cf8062319ed7)|原作者实现，以子模块固定到论文复现使用的提交|
|[baseline](baseline)|基础兼容补丁与准备脚本。涉及 I2P 步数开关、控制器 dtype、移除 pinv、CLIP 尾批和 SD fp16 权重加载|
|[reproduction/extensions](reproduction/extensions)|实验新增的 SD attention 提取与门控、FLUX 联合注意力分解、视觉反演代码|
|[reproduction/acceptance](reproduction/acceptance)|独立样本验证、SD3.5 迁移、无目标词视觉试验、计时与基础回归|
|[reproduction/scale](reproduction/scale)|50 对方向提取、批量配对生成、FID 与 CLIP 评测、区间计算|
|[results](results)|论文表 5 对照、汇总表、配对统计、逐图数据及样例|
|[previews](previews/README.md)|按模型、方法分组的编号总览与单张预览；相同编号可对照原生和各改进|
|[tools/build_previews.py](tools/build_previews.py)|由完整实验原图确定性导出预览与源路径清单|

原作归属 Atmyre/CASteer。根目录的 core、scripts、exp 和 imagenet_classes.txt 是导入兼容链接，在 baseline/prepare.sh 生成工作副本后可用。原论文表 5 报告 Mickey FID 89.6，官方代码归档复现为 99.97；本仓库同规模批量对照为 100.39。[论文复现记录](results/sd14/comparison.tsv)
