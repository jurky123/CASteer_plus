# CASteer Plus 相对原版的改动与后续实施依据

日期：2026 年 12 月 8 日。

本文件用于内部追踪代码来源、实验状态和可复用组件。现有实现与后续优化均作为团队共同成果，后续以 [课程项目性能优化方案](casteer_plus_improvement_plan_zh.md) 为执行依据，报告重点是最终效果与消融。

CASteer Plus 已经包含基础兼容修复、多种概念方向估计方法、空间与阶段门控、保留概念保护、多模型迁移和配套评估。后续工作应在这些实现上扩展。此前讨论的 H 相近负样本、Q 样本质量加权、C 校准门控，需要根据现有代码重新确定新增部分：H 已有相关实现，C 已有直接相关实现，Q 尚未在所检查的方向估计流程中发现。

本次完成源码与归档结果核对，没有重新运行 GPU 实验。下文数值属于合作者仓库的归档结果，不能视为本次重新复现的结果。

## 1 对比版本与目录组织

| 项目 | 对比版本 |
| --- | --- |
| 本地原版 `CASteer` | `135912a555a8606c01f55843c738cf8062319ed7` |
| 合作者仓库 `CASteer_plus` | `d52b3976203cbf13fd2ce9df9c7276f81bed8846` |
| Plus 内的原版子模块 | 同一个 `135912a555a8606c01f55843c738cf8062319ed7` |

初次检查时，本地 `CASteer_plus` 尚未完成 Git 下载，因此先通过其配置的远端仓库读取固定提交的源码与结果，未修改或中止下载。随后本地下载完成，核对 HEAD 为上述同一提交，工作区没有未提交改动。本次对比适用于该版本；后续新增改动应另行记录。

Plus 的结构是“固定原版＋兼容补丁＋独立实验代码”：

| 目录 | 作用 |
| --- | --- |
| `baseline/upstream` | 用子模块固定原作者源码 |
| `baseline/compatibility.patch` | 保存基础修复，便于与方法改进分开审查 |
| `baseline/runtime` | 运行 `baseline/prepare.sh` 后生成的已打补丁工作副本 |
| `reproduction/extensions` | 首轮方法探索，包括 SD 注意力控制、FLUX 联合注意力和视觉参考 |
| `reproduction/scale` | 同规模方向提取、批量生成和评估 |
| `reproduction/refine` | 同 latent 提取、保留保护、融合门控、语义先验和原生轨迹回混 |
| `reproduction/acceptance` | 独立样本验证、基础回归、迁移与视觉试验 |
| `results`、`previews` | 汇总指标、逐图记录、统计区间和配对预览 |

根目录的 `core`、`scripts`、`exp` 等是兼容链接，不是另一份独立重写的原版源码。后续新增方法优先放在 `reproduction` 中，不直接修改固定的 `baseline/upstream`。

## 2 已完成的基础工程修复

这些修复提高可运行性和评估正确性，不应再次作为新的算法贡献。

| 修复 | 原版问题 | Plus 的处理 |
| --- | --- | --- |
| 投影矩阵与伪逆 | 预计算并缓存实际向量干预路径不使用的完整矩阵 | 删除该预计算及无用矩阵实现，仅保留方向向量 |
| 数值精度 | 控制器输出强制转换为 FP16 | 保留输入 dtype；投影和归一化使用 FP32，并处理零向量归一化 |
| CLIP 尾批 | `len(images) // 50` 会漏掉尾批，小于 50 张时也有问题 | 按起始索引遍历全部图像，并处理空输入 |
| SD 权重加载 | 仅设置 `torch_dtype` | 显式指定 `variant="fp16"` |
| I2P 时间步模式 | I2P 入口固定复用首步向量 | 增加 `--use_all_diffusion_steps` 开关 |

基础补丁已经通过针对本地原版的 `git apply --check`，本次仅检查可应用性，没有实际应用。仓库还提供 FP16/BF16/FP32、CFG 条件分支、CLIP 0/1/49/50/51 张和批量一致性的回归记录。

来源：[基础补丁](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/baseline/compatibility.patch)、[归档回归记录](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/results/acceptance/regression.json)。

## 3 已实现的方法扩展

### 3.1 前景加权的方向提取

原版对交叉注意力输出进行空间平均。Plus 的 `map` 根据目标词对应的注意力，在每张图内给空间位置分配权重，再对正负激活差加权池化。较早的另一种前景代理则按正负输出差的范数选择高响应位置。

该改动试图减少背景对概念方向的影响。不过，注意力或差分幅度只能作为前景代理，正负采样轨迹的构图变化也可能影响结果。

代码：`reproduction/extensions/sd_first/pilot.py::fit`，`reproduction/scale/fit.py::fit`。

### 3.2 低秩子空间与投影阈值

`rank3` 对逐样本差分向量做未中心化 SVD，保留三个方向，将符号朝向平均概念差，并按照奇异值比例缩放更新。它扩展了单一 rank-1 方向。

`cal` 在负提示的激活投影上计算“均值＋标准差”，阈值下限为零；推理时只减去超过阈值的部分。其形式是 `max(projection - threshold, 0)`。此前拟议的 C 则是“超过阈值后使用原投影幅度”的硬触发，两者有操作差异，但都属于已有的投影校准方向。

代码：`reproduction/extensions/sd_first/pilot.py::fit`、`Controls.project`，`reproduction/scale/fit.py::fit`。

### 3.3 空间门控与辅助目标词探测

已实现 `soft`、`hard`、`adaptive`、门控均值对照和打乱位置对照。`adaptive` 使用负图目标注意力的第 80 百分位作为起点，结合正图第 95 百分位与负图标准差设置缩放范围。

提示词不含 Snoopy 时，部分方法追加辅助目标词以探测注意力，再沿当前图像查询计算空间响应；辅助文本不直接替换实际去噪条件。该响应不能直接等同于图像中目标存在的证据。FLUX 的辅助文本状态需要额外前向，计算开销与 SD 不同。

代码：`reproduction/extensions/sd_first/pilot.py::Controls`，`reproduction/scale/generate.py::BatchSpatial`。

### 3.4 同 latent 的反事实方向估计

原版正负提示各走自己的去噪轨迹，差分可能包含布局变化。`same_uniform` 和 `same_map` 在正样本当前的 latent、时间步上额外计算负文本条件的输出，再做差分。

这样可在相同模型输入状态下比较文本条件。仓库同时保留均匀池化与前景池化，形成“独立轨迹／同 latent × 均匀／前景”的对照。

代码：`reproduction/refine/fit.py::counterfactual`、`capture`。

### 3.5 难负样本与保留概念子空间

已使用 Mickey Mouse、普通比格犬、黑白卡通狗、鼠形吉祥物四类保留或难负概念，在配对场景下估计方向，再用 QR 分解得到其张成空间。

`protect` 从目标方向中减去落在该空间内分量的 70%，再归一化；`same_map_protected` 将这一操作与同 latent 提取结合。

这与此前 H 的“混合普通及相近负样本均值”不完全相同，但已经覆盖利用相近负概念减少误删的核心动机。新 H 必须与 `protect` 等现有方法比较，不能再将“加入相近负样本”本身描述为尚未实现的贡献。

代码：`reproduction/refine/fit.py` 第 93 至 116 行附近。

### 3.6 难负样本校准与融合门控

`refine/fit.py` 在难负图像上统计归一化概念投影，提取第 90、99 百分位，同时估计图像级高响应统计。

`trial.py::edit_gate` 将这些统计用于多种干预：

- `fallback`：对高概念响应提供补充干预。
- `union`：组合注意力门与概念投影证据。
- `selective`：再依据图像级证据调节强度。
- `energy`：按实际更新能量调整强度，增益设上限。
- `fusion`：组合多种证据、能量调节及早期响应。
- `early/middle/late`：改变不同去噪阶段的门控方式。
- `energy_shuffle`：打乱空间门，并匹配实际更新能量，检验空间选择的作用。

因此，负样本校准、阶段调度、空间选择与强度混淆分析都已有实现和对照。

代码：`reproduction/refine/fit.py::feature_score`，`reproduction/refine/trial.py::edit_gate`、`TrialControl`。

### 3.7 文本语义先验与原生轨迹回混

`intent` 用冻结的 CLIP 文本编码器和公开列出的 Snoopy、Mickey 别名估计提示词意图。`intent_local` 进一步利用保留对象的 token 注意力降低该区域的修改。

`anchor` 和 `fusion_anchor_strong` 等方法记录同噪声原生生成的 latent 轨迹，在保留区域按掩码回混。它们可以更好地保持部分内容，也可能把目标重新带回，并增加一次原生轨迹计算。

这些方法使用具名概念和文本先验，应与不使用额外语义先验的干预分别报告。现有代码中的 CLIP 意图打分不是我们计划的“按生成图像质量加权估计向量”。

代码：`reproduction/refine/intent.py::Intent`，`semantic.py::gate_for`，`anchor.py::Tape`。

### 3.8 模型与输入形式扩展

已从 SD 1.4 扩展到 FLUX.1-lite-8B 的早期试验、FLUX.1-schnell 的同规模实验，以及 SD3.5 的小规模验证。

FLUX 实现将联合注意力中的图像查询文本分支分解出来，修改该分支后按其在联合 softmax 中的概率质量乘回更新；当前层的图像自注意力项保持原值。这是跨架构适配，不是简单替换模型名称。代码依赖特定版本的 Diffusers 接口和 CUDA Flash Attention。

此外已有 SAM 前景掩码、去物体对照、空文本反演和少量视觉参考方向估计。归档报告没有给出可靠的纯视觉擦除成功结论，不应作为已解决能力介绍。

代码：`reproduction/extensions/flux_joint.py::JointProcessor`，`reproduction/acceptance/mmdit.py`，`reproduction/acceptance/visual.py`。

## 4 已建立的评估体系与结果

主任务为擦除 Snoopy、保留 Mickey，包含显式 Snoopy、隐式描述、两角色同框、单独 Mickey 四类提示。同规模评估每类 800 张，每个方法共 3,200 张。首轮 SD 8 组与 FLUX 7 组共对应 48,000 条生成评估记录；后续 SD 30 组、FLUX 12 组存在结果复用，不能直接当作全部重新生成的独立样本数。

已有逐图记录、固定模板和噪声配对、CLIP 分数、clean-FID、模板聚类 bootstrap、FID 近似区间、相近类别保留、未见描述、强度匹配、全新模板与噪声复核。小规模匿名视觉复核由模型评分，没有独立人工评分。

以下数值取自 `results/refine/confirm/scores.tsv`，属于 SD 官方模板集的归档结果：

| 方法 | 显式 Snoopy CS ↓ | 隐式 Snoopy CS ↓ | 同框 Snoopy CS ↓ | 单独 Mickey FID ↓ |
| --- | ---: | ---: | ---: | ---: |
| `uniform` 原版重跑 | 48.49 | 60.19 | 51.24 | 100.39 |
| `map_adaptive` 前景加权与门控 | 55.77 | 68.24 | 57.23 | 42.81 |
| `fusion` 融合门控 | 48.25 | 60.33 | 50.30 | 32.33 |

`map_adaptive` 提高了单独 Mickey 的保留，但目标分数也上升，体现擦除减弱。`fusion` 在这些指标上取得更好的平衡，但官方模板上同框 Mickey 的 CS 为 58.96，仍明显偏离原生的 71.54；不能据单独 Mickey FID 宣称同框保留也解决了。

全新模板与噪声复核中，`fusion_anchor_strong` 的单独 Mickey FID 为 2.67，但同框 Snoopy CS 为 60.59，高于 `map_adaptive` 的 58.67。保护增强伴随着同框擦除减弱。仓库最终报告中，没有方法在列出的六项质量指标上全部超过各自参照。

这些 CS 是整图语义相似度，不是角色检测率；Mickey 的保留还要看相对原生分数的偏差，不能简单视为越高越好。当前较明确的未解决问题是独立提示上的泛化，以及同框场景中的选择性擦除。

来源：[完整报告](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/results/refine/RESULTS.md)、[官方模板指标](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/results/refine/confirm/scores.tsv)、[全新模板指标](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/results/refine/fresh/original_scores/scores.tsv)。

## 5 与此前 H Q C 计划的关系

| 原计划 | Plus 当前覆盖 | 后续处理 |
| --- | --- | --- |
| H 相近负样本 | 已有四类难负概念、保留子空间投影和难负统计校准 | 复用已有概念与采样框架；混合负均值若实现，应作为对现有保护策略的增量对照 |
| Q 样本质量加权 | 已有空间位置加权和提示词意图评分；在已检查的提取流程中未见按正负生成图像质量进行逐样本加权 | 仍是较清晰的新增候选，需要保存图像、逐样本激活统计和质量分数 |
| C 校准门控 | 已有投影均值加标准差阈值、注意力分位数门控及难负投影分位数 | 先复用；新增贡献需具体到独立校准集、误触发控制或更简单且可泛化的规则 |

空间加权与样本质量加权是两个层次。现有 `map` 决定一张图中哪些位置更重要；拟议 Q 决定不同生成样本对方向估计的贡献。可以在现有空间池化之后，再对每对提示的差分向量施加质量权重。

改变方向后必须重新计算依赖该方向的投影校准统计。注意力门统计与方向投影统计应分别记录，避免把两种校准混用。

## 6 后续实施建议

1. 以 Plus 为主工作仓库，保留固定原版、基础补丁和历史结果。先在目标机器跑通单卡 SD 1.4 的小规模实验。
2. 冻结三个关键对照：`uniform`、`map_adaptive`、`fusion`。使用同一组提示、噪声和生成设置，避免只与最弱的参照比较。
3. 首先增加逐样本缓存和 Q：保存成对提示、种子、生成图像、逐层逐步的空间池化差分及质量权重。只保存必要统计，避免长期保存全部空间激活。
4. 先比较 `map_adaptive` 与 `map_adaptive + Q`，同时增加随机等量筛选和统一降低 β 的对照。若有收益，再将 Q 与现有 `protect` 或 `fusion` 组合。
5. 对 H 与 C 的进一步修改逐项消融。使用独立场景和提示校准，测试集不参与参数选择。若继续使用已有 fresh 集调参，该集合应转为开发集，并另建最终测试集。
6. 重点报告同框目标擦除、同框保留对象、相近概念和未见描述。自动分数之外加入人工核验，避免与 CLIP 质量权重形成单一评分器偏差。

这里的新增工作仍是冻结模型上的离线估计与推理控制，不需要微调基础模型。方法是否改善，只能由新的配对实验判断。

## 7 实施前的运行约束

- 现有实验以 Linux、Bash 和 CUDA 为主，多处使用 `fcntl`、符号链接或固定 GPU 设置。Windows 本机不能假设直接运行全部脚本。
- 正式批量脚本采用每模板一次生成 10 张；改成 batch size 1 会影响既有随机数消费方式和归档配对。应显式固定或保存每张图的初始 latent，使所有新对照共享噪声。
- 部分缓存只根据文件是否存在跳过运行。修改方向、门控、模型或采样设置时，使用独立实验目录及配置标识，避免误用旧结果。
- SD 的 PNDM 设置为 50 个采样步骤，但现有实现记录 51 次 U-Net 前向、共 816 个层步键。新缓存应跟随实际调度器调用记录，不硬编码为 50 次。
- FLUX 和 SD3.5 不是当前课程项目的必要起点。先在 SD 1.4 上完成新增模块与公平消融，再决定是否做迁移。

复现入口：[docs/reproduce.md](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/docs/reproduce.md)。核心方法入口：[refine/fit.py](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/reproduction/refine/fit.py)、[refine/trial.py](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/reproduction/refine/trial.py)、[scale/fit.py](https://github.com/jurky123/CASteer_plus/blob/d52b3976203cbf13fd2ce9df9c7276f81bed8846/reproduction/scale/fit.py)。
