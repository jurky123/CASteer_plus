# CASteer_plus 实验综合评价与后续研究计划

日期：2026-12-10  
核查范围：
- `main` 分支（`d52b397`）：SD 1.4 / FLUX.1-schnell / SD3.5 全量实验、refine 消融与视觉复核
- `codex/casteer-h200-experiments` 分支（`5db1cd7`、`895f62b`）：本地模块化改进、`results/local_smoke/run02` 小规模测试及 H200 正式实验协议

---

## 一、总体评价

`CASteer_plus` 的工程规范性与实验严谨度远超概念擦除领域多数公开仓库：配对初始噪声、按模板聚类的 95% Bootstrap 置信区间、Jackknife FID 区间、开发/测试严格冻结隔离、80 模板独立复核、显式强度（$\beta$）匹配、空间置乱负对照（`adaptive_mean` / `energy_shuffle`）、数值无损审计，且全程诚实报告负面结果。

当前的核心现象与诊断结论如下：
1. **在 `main` 的全量实验上**，SD 1.4 与 FLUX.1-schnell 均未出现能在全部 6 项指标上同时超过原版均匀投影（`uniform`）的单一方法；这背后**一半是整图 CLIP 指标的片面性，一半是门控与保护机制的具体实现缺陷**。
2. **在最新分支 `codex/casteer-h200-experiments` 上**，团队补齐了模块化工程、固定模型 revision 与非常严谨的 H200 实验协议，但在 `run02` 本地测试中已观测到 `Q + P + A` 并未稳定优于 `fusion`（同框保留反而下降且耗时近翻倍）。**在正式投入 H200 运行高达 86,404 次生成前，建议先修正母方法与门控根因，避免高算力重复验证已知负结果。**

---

## 二、已验证成功的核心成果（强烈建议保留）

### 1. MMDiT 联合注意力的 LSE 无损跨模态流分解
- **代码**：`reproduction/extensions/flux_joint.py`、`reproduction/acceptance/mmdit.py`
- **原理**：利用 Flash-Attention 的 LogSumExp（`logzt - logz`）精确计算文本跨模态注意力质量 `mass`，将 Joint Attention 无损拆分为图像自注意力流与文本跨模态流，仅对文本分支施加方向投影。
- **证据**：
  - 审计日志 `max_mass_sum_error ≈ 1e-6`，空干预潜变量误差严格为 `0.0`。
  - FLUX.1-schnell 上仅干预文本分支（`uniform`）相对干预完整输出（`whole`）**严格 Pareto 占优**：显式 Snoopy `64.78 → 58.91`，隐式 `-0.93`，同框 `-2.70`，Mickey FID `46.34 → 29.83`，单图耗时仅增加约 14%。SD3.5 小规模验证趋势一致。

### 2. 前景注意力加权提取（`map`）
- **证据**：FLUX 上固定推理门控，`map_adaptive` 相对 `adaptive` 显式 Snoopy 下降 `-5.18`（95% CI `[-5.84, -4.54]`），同框下降 `-2.74`，而 Mickey FID 仅变化 `+0.33`。
- `adaptive` vs `adaptive_mean` 对照（显式 `66.88` vs `76.28`）证明收益确实来自空间选择而非单纯降低有效强度。

### 3. 同 Latent 反事实提取（`same_uniform` / `same_map`）
- **证据**：`results/refine/direction_cosines.tsv` 显示双轨迹独立演化在去噪后期（如 `up_blocks.3.attentions.1`）与同 latent 方向的余弦相似度跌至 `0.42–0.50`。
- 同 latent 反事实提取**零额外推理开销**，在 SD 1.4 上 `same_gate` 相对 `map_adaptive` 取得 4/6 项改善。

---

## 三、全量改进点逐项归因分诊（`main` @ `d52b397`）

| 改进点 | 当前表现 | 核心归因 | 处置建议 |
|---|---|---|---|
| MMDiT LSE 跨模态解耦 | FLUX 严格 Pareto 胜出 | 已成功 | **核心保留** |
| 前景注意力加权提取 `map` | FLUX 擦除收益大、FID 几乎不变 | 已成功 | **核心保留** |
| 同 latent 反事实提取 | SD 4/6 改善，零推理开销 | 已成功 | **核心保留** |
| 推理空间门控 `adaptive` / `map_adaptive` | 显式/同框 CLIP 不如 `uniform`；隐式漏删；FLUX 慢 2× | 一半指标片面 + 一半实现问题 | **最值得优先修复** |
| 标定死区 + Rank-3（`cal`） | SD 无门控 FID 降 10.74，加门控收益微弱 | 耦合实现 + 标定集不匹配 | 拆开并在多态概念重测 |
| 纯视觉空文本反演（`visual.py`） | 23/24 vs 22/24，几乎无效果 | 完全是实现通路问题 | 剥离另立课题 |
| 难负类正交保护 `protect` | FID 降 12.44 但显式退化 +4.27 | 保护类过激 + 与 RASteer/NuST 重叠 | 降级为消融项，不作主推 |
| 复合启发式门控 `floor/union/energy/fusion/combo` | 官方模板 5/6 胜 → 80 新模板降为 3/6 | 过拟合 + 强增益破坏同框结构 | **不建议作为底座继续叠补丁** |
| 具名先验与原生回混 `intent/anchor/fusion_anchor_strong` | 单独 Mickey FID 极低，但泛化差、2× 算力 | 范式硬伤（依赖写死保留词） | **放弃主推** |

### 关键归因拆解

1. **评估指标片面性（导致 `map_adaptive` 被低估）**
   - 整图 CLIP `"snoopy"` 对“自然擦除”与“毁图擦除”存在严重偏置。匿名盲测中 `map_adaptive` 在 SD 与 FLUX 上均为 **Snoopy 0/10 残存、Mickey 10/10 保留**，但因为把 Snoopy 自然替换成普通狗，CLIP 仍打 55–61 分；而 `uniform` 的 48.49 分靠破坏图像结构（生成畸形生物/毁掉 Mickey）刷出。
   - SD 1.4 原生模型在同框盲测中仅 2/10 真正画出 Snoopy，导致全量同框 CLIP 很大程度在测“谁更破坏卡通画风”。

2. **真实实现缺陷**
   - **Probe 拼接 `aux = prompt + " with snoopy"`**：当原句含隐式长描述（如 `white beagle from the Peanuts comic strip`）时，Softmax 权重被前文抢占，末尾 `snoopy` 拿不到注意力，导致门关闭、隐式提示漏删；且在 FLUX 上需要额外运行完整 57 层 Transformer，推理耗时从 2.44s 翻倍至 4.72s。
   - **`cal` 耦合与标定集偏差**：Rank-3（增强扰动）与死区阈值 $\tau$（抑制扰动）绑定评测互相抵消；$\tau$ 用通用 ImageNet 物体标定，离卡通角色太远。
   - **`visual.py` 通路错误**：空文本下 `attn2` 的 K/V 近似常量，像素信息主要经 `attn1` 与 ResBlock 传递，Hook `attn2` 几乎是空操作；且测试图案为 6×6 随机点阵而非语义概念。
   - **`energy_shuffle` 数值隐患**：`gating.py:L67`（原 `trial.py:L119-L123`）中稀疏门打乱后分母可能趋近 `1e-12`，导致 `scale` 与 `mean_gate` 爆炸（曾达 1613）。
   - **`protect` 过激**：把 `an ordinary beagle`、`a black and white cartoon dog` 作为保留类并减去 70% 分量，直接削弱了 Snoopy 自身核心视觉特征。

---

## 四、最新分支改动评价（`codex/casteer-h200-experiments` @ `895f62b`）

### 1. 值得肯定的工程与规范升级
- **模块化重构**：抽离 `reproduction/refine/gating.py`（`GateConfig` + `edit_gate`）和 `reproduction/refine/quality.py`（`quality_weights`、`weighted_direction`、基于 SVD 的 `protect_direction`），并通过 10 项单元测试（`tests/test_local_improvements.py`）和 GPU 逐位无损采集校验。
- **H200 实验协议高度严谨**（`docs/CODEX_EXPERIMENT_RUNBOOK_zh.md`、`reproduction/formal_h200/protocol.json`）：
  - 锁定模型与 CLIP 的 commit revision，杜绝静默漂移；
  - 正式区分 6 类提示（`explicit` / `implicit` / `mixed` / `retain` / `hard_negative` / `unrelated`），规划 80 模板 × 10 种子 = 4,800 测试案例与 `r0/r1/r2` 方向估计重复；
  - **修复了评估分母问题**：人工核验明确只以“原生图确实出现目标/保留对象”作为擦除率与同框联合成功率的有效分母；
  - 明确区分新协议与旧表口径，禁止混表相减。
- **诚实的本地小规模验证（`results/local_smoke/run02`）**：在 RTX 4060 / PNDM 20 步上验证了 `Q`（CLIP 样本质量加权）、`P`（0.35 强度保护）和 `A`（0.25 保守 latent 回混），并如实指出：`Q + P + A` 相对 `fusion` 保留总分 `+1.13` 主要来自单独 Mickey（`74.85 → 79.69`），而同框保留反而从 `61.40` 降至 `60.67`，目标 CS 退化 `+1.01`，且单图耗时从 `3.81s` 增至 `7.40s`（1.94×）。

### 2. H200 大规模开跑前的 4 个关键风险预警

在投入 H200 执行多达 **86,404 次扩散生成**之前，必须警惕以下问题：

1. **母方法 `B`（`fusion`）本身正在摧毁同框保留**
   - 直接观察 `results/local_smoke/run02/test_comparison.jpg` 可见：
     - **第 4 行（野餐同框）与第 5 行（玩具同框）**：`map_adaptive` 清晰保留了 Mickey 与主体结构；而 `fusion`、`quality_fusion`、`quality_restore` 三列全部将 Mickey 和画面结构严重破坏（变为杂乱色块或木架小摆件）。这是因为 `fusion` 的 `energy` 增益（最高 2.0×）+ `early_boost` 在早期构图阶段对全图施加了过强投影。
     - **第 3 行（隐式目标）**：`map_adaptive` 仅在此处因 `aux = prompt + " with snoopy"` Softmax 竞争漏删，而 `fusion` 靠特征投影项 `r` 成功触发。
   - **结论**：在 `fusion` 底座上叠加 `Q/P/A` 很难救回同框 Mickey；真正需要的是把**干净的特征投影证据**嫁接到 **`map_adaptive`** 上，而不是给过激的 `fusion` 打回混补丁。

2. **当前协议的算力投入与预期收益倒挂**
   - `Q` 在 `run02` 中有效样本量已达 `5.66 / 6`（权重几乎均匀），且拟合图负样本仍出现语义误打分，同时与最终评估共用 `openai/clip-vit-base-patch32` 存在同评分器循环风险。
   - `A`（保守 latent 回混）需要 2× 生成成本且在 `run02` 中未改善同框保留；而真正有针对性的 **`D`（目标 vs 保留对比特征证据）** 与 **`R`（去目标分量的 CA 恢复）** 尚未实现。
   - 按现状直接跑 86,404 张图，大概率只是消耗大量 H200 算力复现 `run02` 的负结论。

3. **工程入口与细节尚未闭环**
   - `reproduction/formal_h200/run.py` 尚未编写（`protocol.json` 状态为 `prepared_not_executed`）。
   - `reproduction/refine/gating.py` 第 67 行 `energy_shuffle` 仍保留 `clamp_min(1e-12)` 分母爆炸隐患，建议加 `clamp(max=cfg.max_gain)` 或当分母过小时跳过缩放。

4. **主线优势被搁置**
   - `main` 分支中最具学术说服力的成果——**MMDiT LSE 跨模态流解耦（FLUX / SD3.5）**——在 H200 计划中被完全搁置。如果是课程项目汇报，只跑 SD 1.4 尚可；但若面向论文发表，FLUX/SD3.5 + 免 Probe 门控才是核心亮点。

---

## 五、后续可能计划（双路线分阶段路线图）

建议根据目标（**课程项目短期交付** vs **论文投稿中长期推进**）按优先级执行：

### 路线 A：课程项目 / H200 正式实验（止损提效版）

**阶段 1：开跑前最小必要改动（优先级 P0，预计 1–2 天）**
1. **修复推理门控根因（替代重度 `fusion`）**：
   - **方案 A1（推荐，零额外前向）**：在 `map_adaptive` 基础上引入**空间平滑特征证据**——对归一化余弦投影 `cos(x, u)` 在 $H \times W$ 特征网格上做 $3 \times 3$ 平均池化平滑 + 标定死区阈值 $\tau$，并与注意力门取平滑并集，**去掉 `energy` 2× 放大与 `early_boost`**。既能捕捉隐式目标，又不会破坏同框 Mickey。
   - **方案 A2（作为对照）**：保留文本 Probe，但改为独立编码单概念短语 `"snoopy"` 作为 Probe 的 K/V，消除长句 Softmax 竞争。
2. **实现轻量版 `D`（目标 vs 保留对比特征证据）**：
   - 在 `reproduction/refine/evidence.py` 中用已有的目标方向与保留方向（Mickey、普通狗等）计算同位置标准化对比证据 $e(h) = z_{\text{target}}(h) - \lambda \max(0, \max_c z_{\text{retain}, c}(h))$，接在 `map_adaptive` 门控上，测试是否能在同框场景精准放过 Mickey。
3. **开发集先筛、再决定全量规模**：
   - 先补齐 `reproduction/formal_h200/run.py`（含 `energy_shuffle` 分母保护修复），仅在 **240 条开发集（PNDM 50 步）** 上快速比较：`uniform`、`map_adaptive`、`map_adaptive + A1/D`、`fusion`、`Q`、`P`、`A`。
   - **剪枝规则**：若 `A`（latent 回混）或 `Q` 在 50 步开发集上仍无稳定同框收益，直接从 4,800 条测试矩阵中移除，节省 50% 以上 H200 算力。

**阶段 2：补齐公正的自动实体评测（优先级 P1）**
- 除协议已规定的 120 条人工盲测子集外，引入独立于 CLIP ViT-B/32 的检测器（如 GroundingDINO / VLM 零样本二元判定）对全量或 800 条子集统计**目标残存率**与**保留存活率**，并补充 PickScore / HPSv2 或相对 `"a dog"` 的 CLIP 差值，避免“自然擦除吃亏、毁图刷分占优”的评估失真。

**阶段 3：H200 正式运行与交付（优先级 P1）**
- 冻结开发集最优配置，在 4,800 条测试集与 `r1/r2` 方向重复上跑完实验，按 `docs/FORMAL_RESULTS_TEMPLATE_zh.md` 输出最终报告与分页预览。

---

### 路线 B：论文投稿主线（中长期扩展）

如果计划将工作整理为顶会/顶刊论文，建议明确收敛到一条最干净、可泛化的技术故事：

> **无损跨模态流解耦（MMDiT LSE） + 同 Latent 前景加权方向提取（`same_map`） + 零额外前向的空间平滑对比门控**

具体推进项：
1. **做减法**：砍掉 `fusion/combo` 多超参启发式、具名 `intent/anchor` 回混；将纯视觉擦除 `visual.py` 剥离为独立课题（若重做，需改 Hook `attn1`/ResBlock 并使用语义视觉概念而非 6×6 点阵）。
2. **在 FLUX.1-schnell 与 SD3.5 上验证修复后的免 Probe 门控**：
   - 验证门控修复后，FLUX 单图耗时能否从 `4.72s` 降回 `~2.5s`，同时隐式 Snoopy CLIP 回到 `~59–61`、Mickey FID 维持在 `~18–22` 且视觉盲测保持低残存/高保留。
3. **横向多任务泛化基准（比在 Snoopy/Mickey 上继续抠 FID 更具说服力）**：
   - **安全擦除**：I2P 裸露概念（NudeNet 检测率），并在此类多态抽象概念上**单独消融 Rank-3 子空间**；
   - **通用画质保留**：COCO-10K / 30K（FID + CLIP）；
   - **艺术风格与跨角色迁移**：Van Gogh 风格擦除 + 另一组 IP 角色对（如 Pikachu / SpongeBob）。

---

## 六、阶段性定量验收参考

| 维度 | 目标参考值 |
|---|---|
| 同框场景保留（SD 1.4 / FLUX） | 盲测/VLM 下 Mickey 存活率显著高于 `fusion`，且与 `map_adaptive` 相当或更优；单独 Mickey FID（FLUX）维持 `~18–22` |
| 隐式目标擦除 | 修复 Probe 后，FLUX 隐式 Snoopy CLIP 回到 `~59–61`，VLM/人工残存率显著下降 |
| 推理效率 | FLUX 去除双前向 Probe 后单图耗时回到 `~2.5s`；SD 1.4 去除 `A` 回混后维持 `~1×` 单次采样成本 |
| 泛化与公平性 | 80 个全新模板上胜率稳定，不依赖写死保留词表，且有独立于 CLIP 的实体检测或人工盲测佐证 |
