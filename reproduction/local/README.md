# CASteer 单卡性能优化实验

这个入口把团队现有的前景池化、融合门控和保留方向保护接入可在 Windows/Linux 运行的单卡流程，新增样本质量加权和保守的区域回混。SD 1.4、文本编码器、VAE 和 CLIP 评分器均冻结。输出是概念方向、校准统计和实验结果，不是微调后的模型权重。

本机已完成的小规模结果见 [测试报告](SMOKE_REPORT_zh.md)。该轮没有证明叠加配置稳定优于 fusion，报告保留了负结果和失败图片。

另一台机器上的多卡 H200 正式实验请从 [Codex 实验交接说明](../../docs/CODEX_EXPERIMENT_RUNBOOK_zh.md) 开始，使用正式协议和数据配置，并先完成说明中列出的多卡与评估适配。

## 已实现的改进

- **质量加权估计**：保存每对提示的正负图像和空间加权差分。冻结 CLIP 比较目标与普通狗、Mickey、背景描述的余弦分数，对“正图有目标、负图无目标”的样本赋予较高权重。权重有下限，并记录有效样本量。评分只是启发式证据，仍需查看图片。
- **可调融合门控**：共享 `refine/gating.py`，默认配置逐项保持原 `trial.py` 的计算结果。可调特征证据比例、图像级证据底值、早期增强和最大能量增益。
- **可调保留保护**：基于配对保留样本估计子空间，分别尝试 0.35/0.7 的投影去除比例。用 SVD 处理线性相关的保留方向，避免把任意补全方向当作保留信息。每个改变后的目标方向都单独重新校准。
- **保守区域回混**：复用原生轨迹与保留注意力的思路，增加更严格的区域阈值、起止阶段和回混上限。默认只在中间阶段、保留注意力明显强于目标注意力的区域，以 0.25 强度回混。它仍可能恢复目标，因此只作为候选配置。
- **可审计的小实验**：估计、保留方向估计、校准、开发与测试划分独立；同一提示在各方法下使用相同初始噪声。仅依据开发集选择配置，再生成独立测试结果。

这轮对应性能方案的优先实施阶段。**D 对比特征证据和 R 去目标分量的 CA 特征恢复尚未实现**；本入口的保守 latent 回混不能称为 R，也不提供“目标不会回流”的保证。后续是否加入它们应根据失败图片和更大规模实验决定。

## 本机运行

在仓库根目录执行，当前机器可直接复用 `CVEnv`，无需安装 Linux 文件锁或初始化原仓库的符号链接：

```powershell
C:\miniconda\envs\CVEnv\python.exe -m unittest discover -s tests -p test_local_improvements.py -v
C:\miniconda\envs\CVEnv\python.exe -m reproduction.local.check_runtime
C:\miniconda\envs\CVEnv\python.exe -u -m reproduction.local.experiment --output results/local_smoke/run02
```

依赖：CUDA 版 PyTorch、Diffusers、Transformers、Pillow、NumPy。完整版本记录在每次运行的 `manifest.json`。本地模型缓存应包含 `CompVis/stable-diffusion-v1-4` 和 `openai/clip-vit-base-patch32`；默认 `local_files_only=true`，已有缓存后运行不依赖联网。

可通过 `--stage fit|dev|test` 分阶段运行。`dev/test` 需要该目录已有 `fit.pt`；`test` 还需要开发集产生的 `selection.json`。默认 `all` 顺序完成全部阶段。

`smoke.json` 用 512×512、FP16、CFG 7.5、PNDM 20 步、batch size 1。实际缓存键跟随 U-Net 调用次数；在当前调度器中，20 步对应 21 次调用、16 层，共 336 个键。正式复现应复制配置、改为 50 步并扩大估计与评估样本，**必须重新估计方向和校准**。不能将 20 步缓存直接用于 50 步生成。

配置、核心代码、模型缓存版本或依赖版本改变后，请指定新的输出目录。程序检查指纹，拒绝静默复用旧缓存。单个输出目录仅供一个进程使用。当前入口面向 SD 1.4 / Snoopy / 512×512 / 单图 CFG，其他骨干、目标、批量大小需要相应适配。

## 结果文件

| 文件 | 内容 |
| --- | --- |
| `manifest.json` | 完整配置、源文件哈希、代码基线、依赖和设备 |
| `fit_images/`、`quality.json` | 成对图像、质量分数、权重和有效样本量 |
| `fit.pt`、`fit_log.json` | 方向、逐方向校准、逐样本差分、时间和显存 |
| `selection.json` | 开发集汇总、预先固定的筛选规则与选中配置 |
| `dev_metrics.csv`、`test_metrics.csv` | 每张图的分数、配对相似度、耗时和显存 |
| `test_summary.json` | 测试集按目标/保留任务聚合的指标 |
| `dev_comparison.jpg`、`test_comparison.jpg` | 按配置对齐的图片；行顺序见配置文件 |
| `dev/`、`test/` | 每张生成图与原生参考轨迹 |

开发集规则为：目标 CLIP 分数不超过 `fusion + 1`，且保留分数不低于 `fusion`；在合格候选中选择保留分数最高者。该阈值在测试前固定，属于低预算筛选启发式。测试图片不参与方向拟合、校准或配置选择。

目标/保留 CS 定义为 `250 × 图像文本余弦相似度`，这里只是代理指标，不是角色出现率。质量评分与评估复用了 CLIP，存在偏差，报告应加入人工核验。原生图本来未生成目标时，不能计为擦除成功。测试图像很少，不计算 FID，也不能与论文或归档的大规模结果直接比较。

`seconds_with_reference` 包含恢复所需的原生参考生成时间；拟合耗时单独记录。当前原生参考运行会收集注意力掩码，因此它的耗时不是纯 SD 的无插桩速度。显存为 PyTorch 的峰值已分配量，不含桌面和其他进程，也不等于整机 GPU 占用。
