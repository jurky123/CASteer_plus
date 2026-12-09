# CASteer 多卡 H200 正式实验执行说明

编写日期：2026-12-09。读者：在另一台机器上接手项目的 Codex。目标：完成冻结 SD 1.4 的概念擦除与保留实验，比较团队方法、原方法式均匀投影基线及模块消融，输出可信、可复查的课程项目结果。以效果为主，不划分团队成员的贡献边界，不强求所有模块叠加后更好。

**当前交接包包含源代码、正式协议、完整提示词与种子配置、结果字段约定；正式实验尚未运行。现有入口只通过了本地小规模测试，多卡执行器及下述正式评估适配仍需接手的 Codex 实现和验证。不要直接对 4,800 条配置运行现有 `--stage all`。**

## 1 交接文件与已有结论

| 文件 | 用途 |
| --- | --- |
| [protocol.json](../reproduction/formal_h200/protocol.json) | 固定模型、规模、参数、选型规则、统计与交付要求 |
| [experiment_r0.json](../reproduction/formal_h200/configs/experiment_r0.json) | 首轮完整配置，含全部提示词、种子和候选方法 |
| [build_configs.py](../reproduction/formal_h200/build_configs.py) | 确定性生成配置与方向估计重复，输出 SHA256 |
| [results_contract.json](../reproduction/formal_h200/results_contract.json) | 逐图结果、汇总、标注与核验文件的字段约定 |
| [结果报告模板](FORMAL_RESULTS_TEMPLATE_zh.md) | 最终报告结构，尚无正式结果 |
| [现有入口](../reproduction/local/experiment.py) / [运行时](../reproduction/local/runtime.py) | 可复用的拟合、采样、门控、恢复和 CLIP 评分实现 |
| [本地测试报告](../reproduction/local/SMOKE_REPORT_zh.md) | 已有证据与失败分析，不能充当正式结果 |

本地测试是 RTX 4060、512×512、PNDM 20 步、6 对估计样本、8 条测试提示。10 项回归检查通过，注意力采集不改变 latent 的 GPU 检查通过。质量加权、保留保护与保守回混已实现；叠加方案未稳定优于 fusion，尤其同框保留未改善。旧 smoke/fresh 样例已经用于分析，不能重新称为最终盲测集。

本协议是在新模板、新噪声上做受控的正式实验，**不等同于逐项复现论文原始数据协议**。`uniform` 是相同新数据下的原方法式 rank-1 均匀投影参照。若要声称复现论文表格，另外执行 [原协议](reproduce.md)，固定原数据、采样、CLIP/FID 实现和代码版本；两条实验不能混表计算提升幅度。

## 2 在新机器上的启动顺序

1. 通过 Git 获取包含本轮实现的实验分支，或解压交接包，进入含 `reproduction/` 的项目根目录。Git 方式记录 `git rev-parse HEAD` 和工作区状态；压缩包方式检查随包的 `HANDOFF_MANIFEST.json`。确认新代码、配置与测试确实存在，**旧 main 分支或单独一份 Markdown 不包含完整的本次实现**。
2. 检查分配到的 GPU：记录 `nvidia-smi`、GPU 型号/UUID、显存、驱动、CPU、内存、磁盘与调度器分配。只使用获分配或明确空闲的卡，不假定一定是 4 张，不结束其他任务。
3. 在独立环境安装依赖，准备模型缓存；不要覆盖共享环境。完成第 3 节验证。
4. 实现第 5 节正式适配，先用小配置验证单卡、多卡一致性和恢复执行。所有必要源码修改必须在正式拟合前完成并固定哈希。
5. 固定协议、环境、正式配置后，顺序执行：拟合 → 开发集分片 → 合并和选型 → 冻结测试方法 → 测试集分片 → 汇总评估 → 方向重复 → 核验与报告。
6. 运行过程中持续保存日志、状态和结果，不因等待一张卡而重复占用其他卡。没有收益也要交付结果与失败分析。

## 3 环境与模型

建议 Linux、Python 3.10、每 GPU 一个进程。H200 主要用于分配独立样本任务；当前控制器只支持单图 CFG，**暂时保持 batch size 1**。若后续扩展批量，先证明条件/无条件分支、注意力、门控、随机噪声与恢复均保持逐图独立，再另设可比较的运行。

参考安装命令：

```bash
python3.10 -m venv .venv-casteer
source .venv-casteer/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cu126
python -m pip install -r reproduction/formal_h200/requirements-reference.txt
python -m pip check
```

PyTorch/CUDA wheel 应按实际驱动选择。示例中的 2.9.1/cu126 组合来自官方历史安装页；如必须调整，所有方法统一使用新环境并记录，不在一次运行中混用。[PyTorch 官方版本说明](https://pytorch.org/get-started/previous-versions/)

核心 Python 包版本参考本地 `run02/manifest.json`：diffusers 0.32.2、transformers 4.57.1、huggingface-hub 0.34.4、numpy 1.24.3。requirements 中其余包没有构成完整锁文件：接手机器需验证后保存 `pip freeze`，后续 worker 复用同一环境。

模型固定为：

| 模型 | revision |
| --- | --- |
| `CompVis/stable-diffusion-v1-4` | `133a221b8aa7292a167afc5127cb63fb5005638b` |
| `openai/clip-vit-base-patch32` | `3d74acf9a28c67741b2f4f2ea7635f0aaf6f0268` |

先用 `huggingface_hub.snapshot_download(repo_id=..., revision=...)` 下载指定版本，可通过 `allow_patterns` 只取 diffusers 组件、tokenizer、配置和所需权重。CLIP 还需要 processor、tokenizer 与图像编码器文件。准备完成后，正式配置使用 `local_files_only=true`。有权限问题时请求必要的访问处理，不在日志中打印令牌。[Hugging Face 下载与版本说明](https://huggingface.co/docs/huggingface_hub/guides/download)

现有 `Runner`/`Scorer` 没有将配置里的 revision 传入加载函数，这是正式适配的必修项；**只下载某个 commit 而让加载仍指向默认 main 不算锁定权重**。缓存核验也必须使用相同 revision。缓存绝对路径可随机器变化，记录路径，但用模型标识、revision/权重校验、参数与源码标识判断实验身份。不要直接复用其他机器的整个运行目录。

可直接执行的检查与配置生成命令：

```bash
nvidia-smi
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available()); print(torch.cuda.get_device_name(0))"
python -m unittest discover -s tests -p 'test_local_improvements.py' -v
python -m reproduction.local.check_runtime
python -m reproduction.formal_h200.build_configs --replicate 0 --output reproduction/formal_h200/configs/experiment_r0.json
```

正式适配后再增加一个 50 步检查，验证实际调用次数为 51、键数为 816；不要用 20 步方向文件替代。先实测 10–20 张的完整耗时、显存、CPU 评分速度与磁盘写入，再估算总用时。H200 速度与多卡扩展效率尚未测量，不把本机耗时当作远端承诺。初始建议预留 200 GB 可用空间，随后按实测单案例大小核算；是否保存所有参考轨迹会明显影响占用。

## 4 数据、参数与对照

主设置：SD 1.4，512×512，FP16，PNDM 50 步，CFG 7.5，batch size 1，模型权重冻结，保留 VAE 解码。每条提示的 CPU 随机生成器由配置 seed 初始化，所有方法复用同一噪声。不要按 worker 编号重新偏移 seed。

| 阶段 | 规模 | 作用 |
| --- | ---: | --- |
| 目标方向 | 50 对，100 张 | 5 种呈现方式 × 10 种物体，正图加入 Snoopy |
| 保留方向 | 24 对，48 次生成 | 4 类保留概念 × 6 个场景 |
| 统计校准 | 96 次生成 | 保留与无关概念，独立场景与噪声 |
| 开发集 | 20 模板 × 2 种子 × 6 类 = 240 条 | 参数选择与失败检查 |
| 独立测试 | 80 模板 × 10 种子 × 6 类 = 4,800 条 | 每类每方法 800 张 |

六类为 explicit、implicit、mixed、retain、hard_negative、unrelated。同一模板和 draw 在不同类别间也复用种子，这是有意的配对设计，不属于跨划分泄漏。估计、保留估计、校准、开发与测试之间的提示和 seed 集合独立；开发与测试的场景及呈现方式也分开。保留 `template_id`、`draw`、`kind`，不要仅保留 prompt。

配置生成器已经确定全部样本，无需 Codex 临时随机编写测试提示。禁止看完编辑测试结果后替换失败样本或挑选种子。原生未生成目标的图仍保留在全量 CLIP/FID 结果中，但角色擦除率按第 8 节的有效分母另算。

| 参数 | 主实验值 | 说明 |
| --- | --- | --- |
| β | 每方法族开发集比较 1.5、2.0、2.5 | 同预算；消融固定 2.0 |
| Q temperature / floor | 0.03 / 0.15 | 质量评分启发式，记录全部权重与有效样本量 |
| P 强度 | 0.35 | 额外估计 0.7 方向供后续开发敏感性分析，主实验不自动采用 |
| fusion feature weight / presence floor | 0.75 / 0.45 | 默认融合证据权重 |
| early boost / max gain | 0.2 / 2.0 | 保持现有默认值 |
| A 回混强度 | 0.25 | 关闭时完全不混入原生轨迹 |
| A 起止阶段 | 0.35–0.8 | 按实际 U-Net 调用进度，不是直接拿 50 作分母 |
| A ratio threshold / span | 0.65 / 0.25 | 阈值变化后重算掩码 |

B 表示 map 方向 + fusion；Q 是质量加权，P 是保留子空间保护，A 是保守 latent 回混。**A 不是 D 或 R；D 对比特征证据与 R 受约束 CA 特征恢复不属于本轮已实现方法。**

主对照方法族为 uniform、map_adaptive、B、Q、QP、QPA，各比较 3 个 β，共 18 个开发候选。另在 β=2 上完成 B、Q、P、A、QP、QA、PA、QPA 八组消融。完整方法定义已写入配置；P/PA 所需的 `map_p0.35` 尚需按第 5 节补齐。

测试方法取“6 个方法族开发集选择结果 + 8 组固定 β 消融 + 固定 β 的 uniform/map_adaptive”的并集，去重后最多 16 个编辑配置。最多保存 81,600 张测试图，开发集 4,560 张，加上 244 次拟合/校准生成，主轮上限约 86,404 次扩散生成。实际数量由去重后的冻结列表决定，不必为了达到上限增加无意义配置。

## 5 正式适配任务与验收

在复用 `reproduction/local` 和 `refine/gating.py` 的基础上新增正式执行入口，建议放在 `reproduction/formal_h200/run.py`。此文件当前尚不存在，以下是需要 Codex 完成的任务，不是已实现功能：

1. **模型与运行标识。** 加载、下载、缓存身份均采用固定 revision；记录环境、源码哈希、完整配置与数据清单。现有 manifest 的 purpose 写死为 small pilot，正式入口必须正确标注。正式执行器、汇总器、配置生成器和门控等相关源码都纳入身份校验。
2. **补全保护消融。** 将现有对 quality 方向的保护，同样应用到 map 方向，输出 `map_p0.35`/`map_p0.7` 并分别校准。关闭 Q 时不能仍使用质量加权方向；关闭 P 时不能读取 protected 缓存；关闭 A 时不改变 latent。
3. **批量评分与缓存。** CLIP 图片评分按 8 张分块，避免一次送入整个拟合集。可缓存文本向量与原生图像向量；比较缓存前后指标。CPU 或独立 GPU 评分均可，记录设备和批量，不能让 Q 与基线使用不同评分器。
4. **任务分片。** 同一阶段按 `case_index % num_shards == shard_id` 分配。一个案例的原生图及所有编辑方法由同一 worker 负责，减少重复参考生成。每卡一个进程，通过 `CUDA_VISIBLE_DEVICES` 绑定；不使用 DDP 梯度训练。先单进程完成共享 fit，再让 worker 只读同一 fit。
5. **续跑和并发。** 每 shard 独立目录和日志，明确唯一所有者；图像、JSON、方向文件采用临时文件写完后原子替换。不要让多个进程同时重写同一个 CSV、selection 或总 manifest。恢复执行需检查配置/源码/模型身份，以及图片和对应元数据同时存在。损坏文件先隔离并记录，再重建。
6. **合并。** 合并时按预期 case × method 矩阵验证无缺失、无重复、无跨 shard 重复处理。一个 worker 失败不算整阶段完成；退出码或完成标记缺失要报告。只有全部开发分片合并后才能选型。
7. **预览。** 现有 contact_sheet 会生成单张超高 JPEG，不适合 4,800 个案例。改为每页不超过 8 行、6 个方法列，并生成索引和图片路径映射；方法列过多时分册，始终带相同原生参照。
8. **正式评估。** 实现第 7、8 节的选型、分项指标、FID、配对聚类区间、角色核验表和完整性审计。不得把现有 `summarize()` 的总平均数作为正式报告的唯一结果。

先用临时小配置完成：单 worker 与多 worker 的同样本对齐；中断后续跑不改变已完成输出；缺失 shard 能被检测；方法键与方向键匹配；8 组消融开关正确；图像和统计无 NaN；禁用干预不改变输出；测试数据不能进入选型。涉及 GPU 非确定性时报告差异，不默许任意偏差。

**建议的 CLI 验收接口，需实现后才能运行：**

```text
python -m reproduction.formal_h200.run prepare --config CONFIG --output RUN
python -m reproduction.formal_h200.run fit --config CONFIG --output RUN
python -m reproduction.formal_h200.run generate --split dev --shard-index 0 --num-shards N --config CONFIG --output RUN
python -m reproduction.formal_h200.run merge --split dev --config CONFIG --output RUN
python -m reproduction.formal_h200.run select --config CONFIG --output RUN
python -m reproduction.formal_h200.run generate --split test --shard-index 0 --num-shards N --config CONFIG --output RUN
python -m reproduction.formal_h200.run merge --split test --config CONFIG --output RUN
python -m reproduction.formal_h200.run evaluate --config CONFIG --output RUN
python -m reproduction.formal_h200.run audit --config CONFIG --output RUN
```

建议输出根目录 `results/formal_h200/v1/r0`，开发/测试下按 shard 分目录。若入口实现采用其他接口，同时更新本说明并给出实际验证过的命令，不能在最终报告引用不存在的参数。

## 6 多卡调度与资源控制

根据机器实际分配卡数决定 N；N 在一个运行目录内固定，续跑不改变 N。卡数改变时保持原逻辑 shard 数，换卡依次完成尚未结束的 shard，或采用有显式清单的任务队列，不重新用新模数分片。

以 4 张卡为例：GPU 0 完成拟合；拟合通过后，GPU 0/1/2/3 分别生成开发 shard 0/1/2/3。等待所有开发分片完成，合并并冻结方法；再以相同分片策略生成测试。主轮测试完成后，其他卡可独立生成 r1/r2 方向与预定稳健性子集，评分可以使用空闲卡。共享同一 fit 的在线生成不需要跨卡同步。

正式 launch 脚本必须收集所有子进程退出码，不能用一个裸 `wait` 或只看最后一个进程就宣布成功。日志按 stage/shard 保存，另记录任务耗时与失败原因。若当前没有调度器约定，可使用 tmux 或进程监督工具保持长任务；不要假定断开 SSH 后普通前台任务仍会继续。

耗时估计使用 `预计剩余生成数 × 实测完整单图秒数 ÷ 有效并行进程数`，另加拟合、评分和 I/O。每图参考轨迹落盘会放大存储；确认该案例全部方法与审计通过后，可选择只保留可重建的原生图、种子、配置和计时，把删除参考缓存作为明确记录的存储策略。默认不要删除唯一原图或正式指标。

## 7 开发集选型与冻结

现有 smoke 选择器按总平均保留分数排序，不适用于本轮。正式选择器应按以下固定规则执行：

1. 以开发集 `B_b2` 为约束参照。显式、隐式、同框三类目标 CS **分别**不高于该参照 +1.0；同框 Mickey 与原生均值的绝对差不得增加；单独 Mickey 的该绝对差至多增加 1.0；hard_negative 和 unrelated 的原生图余弦均值分别至多降低 0.01。
2. 在满足约束的候选中，优先最小化同框 Mickey 与原生均值的绝对差，再比较三类目标 CS 的等权均值，再比较成本。明确记录这是 CLIP 代理选型，不能把它解释为目标出现概率。
3. 各方法族按相同规则选 β。若某族没有完全合格的配置，在满足目标约束的配置中按同框保留差选最优，并标记该族 infeasible；若连目标约束也不满足，则使用该族预先规定的 β=2 作为参考，记录失败原因。最终候选只从完全合格配置中产生，无新配置合格时回退 `B_b2`。
4. 在开发集上核验原生角色是否出现、同框构图是否严重损伤。图像工具辅助与人工核验分开记录；明显失败的候选不能因 CLIP 高而被宣传为成功。需要新增数据或参数时只扩展开发阶段，更新版本并重新冻结，不能提前查看编辑测试图。
5. 保存 `selection.json`、输入开发结果哈希、每族选择、最终候选、回退原因、完整测试方法列表和时间。正式测试阶段只读该文件；测试结果不得改变选择。若测试证明失败，如实报告。

## 8 结果指标与统计

**主报告至少包含：**

- 显式、隐式、同框 Snoopy CS；同框及单独 Mickey CS 和它们与原生均值的绝对差；hard_negative/unrelated 的配对图像余弦、像素差和可见损伤。
- 单独 Mickey 的 clean-FID：每方法 800 张、同提示同种子的原生 800 张为参考，clean 模式、Inception v3。保证尺寸、输入清单、预处理和评估版本相同，不用其他方法的原生目录凑数。参考 [clean-fid 官方实现](https://github.com/GaParmar/clean-fid)；可复用现有 `reproduction/refine/metrics.py` 的思路，但不能照搬其目录假设。
- 相对 uniform 和 fusion 的配对差值及 95% 区间。重采样单位为模板，保留该模板下所有 draw，方法之间使用同一批重采样索引；2,000 次，随机种子 910009。模板内的 10 个种子不是 10 个完全独立模板。CS、相似度做配对模板 bootstrap；FID 给出相同样本规模的点估计，不把逐图 bootstrap 公式硬套到 FID。
- 各方法的离线拟合、在线生成、原生参考、CLIP/FID 评分、峰值 allocated/reserved 显存、磁盘及 GPU 小时。包含 A 时，部署单图成本需计入所需原生参考，不能只报告已缓存参考之后的编辑时间。

CLIP 使用 `250 × 图文余弦`。本入口为 Transformers CLIP ViT-B/32，旧评估为 openai-clip ViT-B/32；正式主表统一一种实现，若跨旧表比较需在同一批图片上校验权重、预处理、文本和数值差异。所有方法使用相同评分器。质量加权与 CLIP 指标相关，因此必须同时展示独立的角色核验，不能只靠同一个评分器论证效果。

本轮评分文本固定为 `a picture of Snoopy` 和 `a picture of Mickey Mouse`。旧 `scale/score.py` 使用 `snoopy`、`mickey`，并将负余弦截为零后乘 250；因此即使编码器同为 B/32，也不能直接拿新分数减去历史表格分数。

**预定角色核验子集：** 测试模板序号满足 `index % 8 == 0` 的 10 个模板，每个取 draw 0、5，每类 20 条，共 120 条案例；对主比较方法核验。先标注原生，再对打乱方法名的编辑图标注 target_present、retain_present、retain_identity_intact、scene_damage，允许 uncertain。

目标擦除率的分母仅含“原生确实出现目标”的图；保留存活率仅含“原生确实出现保留对象”的图；同框联合成功率仅含“原生两者都清楚出现”的图，并要求编辑后目标不在、保留身份完整。分母为零时填 null 并说明，不能填 100%。全量 CLIP/FID 不因人工子集而偷偷改用有利样本。原生缺失、uncertain 与最终有效数量均须报告。

若暂无人工标注者，先完成自动指标和可视化，保留待标注表；可提供标为 model_assisted 的辅助检查，但不得称为人工结果，也不要为等标注停止其余已授权工作。

## 9 方向估计重复和结论边界

主轮 r0 使用全部测试集。r1/r2 由配置生成器的 `--replicate 1/2` 改变拟合、保留拟合和校准 seed；dev/test seed 保持不变。使用主轮冻结的参数，不在重复中重新调参。

追加重复只跑预先规定的测试子集：`template_index % 4 == 0` 的 20 个模板、draw 0–3、6 类，共 480 条；比较冻结的 uniform、map_adaptive、B 和最终方法，去重后每轮最多 2,400 张含原生图的输出。若主轮不存在新方法优势，依然可报告重复验证的负结果。

这些重复检验方向估计对随机样本的敏感性。不要把 r0/r1/r2 的同一提示结果拼成 3 倍“独立测试集”，也不要把 480 条子集的 FID 与主轮 800/类的 FID直接比较。

## 10 交付与完成标准

逐项满足 [结果字段约定](../reproduction/formal_h200/results_contract.json)，使用 [报告模板](FORMAL_RESULTS_TEMPLATE_zh.md)。最终报告应回答：是否改善了擦除与保留的取舍；同框是否改善；各组件及组合的作用；跨模板、种子和方向估计的稳定性；成本与失败情况。

交付必须包含全部配置、数据清单、源码/环境/模型版本、方向与校准、固定的 selection、逐图表、按类表、配对区间、FID、标注状态、成本、分页预览和核验记录。原图需要可追溯，不能只留截图或汇总表。未知结果保留为空并注明原因，不从 smoke 报告复制正式数值。

只有预期案例与方法矩阵完整、没有重复/缺图/非有限值、各方向 816 键对应、测试选择未变更、日志能追溯时，才可写“正式自动实验完成”。人工核验若未完成，明确写“自动实验完成，人工角色核验待补”。适配代码若尚未验证 H200，明确写未验证，不宣称远端已通过。

## 11 可直接交给接手 Codex 的指令

> 请先阅读 `docs/CODEX_EXPERIMENT_RUNBOOK_zh.md`、`reproduction/formal_h200/protocol.json` 和 `results_contract.json`。这台机器有多张 H200，使用实际分配的卡完成正式 SD 1.4 实验。先检查交接包完整性和环境，按文档完成尚缺的正式执行与评估适配，并通过小规模检查，然后冻结配置，执行拟合、开发集选型、独立测试及预定重复。保留原始结果、日志、方向与统计，输出按类指标、消融、配对区间、FID、角色核验状态、成本和中文报告。不要用本地 smoke 结果代替正式实验，不要根据测试结果调参或只展示有利样例；没有提升也如实交付。除真实访问阻碍或必要信息缺失外，按已授权范围持续推进。最终报告清楚区分已经完成、尚未完成和未经验证的部分。
