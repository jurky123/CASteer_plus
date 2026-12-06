# Snoopy 擦除与 Mickey 保留实验快照

每组完整确认结果使用 80 个模板，每模板 10 个样本，覆盖显式、隐式、同框和单独 Mickey 四类。下表每种方法使用相同的 100 个样例。缩略图下方记录类别、模板与噪声编号。逐图分数和耗时见各阶段 TSV。

SD 融合门对原版的六项质量点估计改善了五项。单独 Mickey 的 FID 从 100.39 降至 32.33，隐式 Snoopy 分数从 60.19 升至 60.33。独立新模板复核仍在进行。

[SD 核心消融表](confirm/SD核心消融.xlsx) · [SD 分数](confirm/scores.tsv) · [FLUX 分数](flux/confirm/scores.tsv) · [实验协议](../../reproduction/refine/README.md)

| 模型 | 方法 | 预览 |
|---|---|---|
| sd | adaptive | [100 张配对预览](previews/sd/adaptive.jpg) |
| sd | anchor | [100 张配对预览](previews/sd/anchor.jpg) |
| sd | anchor_light | [100 张配对预览](previews/sd/anchor_light.jpg) |
| sd | base | [100 张配对预览](previews/sd/base.jpg) |
| sd | combo | [100 张配对预览](previews/sd/combo.jpg) |
| sd | combo@1.084 | [100 张配对预览](previews/sd/combo@1.084.jpg) |
| sd | combo@1.5 | [100 张配对预览](previews/sd/combo@1.5.jpg) |
| sd | early | [100 张配对预览](previews/sd/early.jpg) |
| sd | energy | [100 张配对预览](previews/sd/energy.jpg) |
| sd | energy_shuffle | [100 张配对预览](previews/sd/energy_shuffle.jpg) |
| sd | fallback | [100 张配对预览](previews/sd/fallback.jpg) |
| sd | floor | [100 张配对预览](previews/sd/floor.jpg) |
| sd | fusion | [100 张配对预览](previews/sd/fusion.jpg) |
| sd | guard | [100 张配对预览](previews/sd/guard.jpg) |
| sd | intent | [100 张配对预览](previews/sd/intent.jpg) |
| sd | intent_local | [100 张配对预览](previews/sd/intent_local.jpg) |
| sd | intent_local@1.5 | [100 张配对预览](previews/sd/intent_local@1.5.jpg) |
| sd | intent_local_neutral | [100 张配对预览](previews/sd/intent_local_neutral.jpg) |
| sd | late | [100 张配对预览](previews/sd/late.jpg) |
| sd | map | [100 张配对预览](previews/sd/map.jpg) |
| sd | map_adaptive | [100 张配对预览](previews/sd/map_adaptive.jpg) |
| sd | middle | [100 张配对预览](previews/sd/middle.jpg) |
| sd | protect | [100 张配对预览](previews/sd/protect.jpg) |
| sd | protect_fusion | [100 张配对预览](previews/sd/protect_fusion.jpg) |
| sd | same_gate | [100 张配对预览](previews/sd/same_gate.jpg) |
| sd | selective | [100 张配对预览](previews/sd/selective.jpg) |
| sd | uniform | [100 张配对预览](previews/sd/uniform.jpg) |
| sd | uniform_gate_same | [100 张配对预览](previews/sd/uniform_gate_same.jpg) |
| sd | union | [100 张配对预览](previews/sd/union.jpg) |
| flux | adaptive | [100 张配对预览](previews/flux/adaptive.jpg) |
| flux | anchor | [100 张配对预览](previews/flux/anchor.jpg) |
| flux | base | [100 张配对预览](previews/flux/base.jpg) |
| flux | combo@1.5 | [100 张配对预览](previews/flux/combo@1.5.jpg) |
| flux | guard | [100 张配对预览](previews/flux/guard.jpg) |
| flux | intent | [100 张配对预览](previews/flux/intent.jpg) |
| flux | intent_local@1.5 | [100 张配对预览](previews/flux/intent_local@1.5.jpg) |
| flux | map_adaptive | [100 张配对预览](previews/flux/map_adaptive.jpg) |
| flux | uniform | [100 张配对预览](previews/flux/uniform.jpg) |
| flux | uniform_gate_same | [100 张配对预览](previews/flux/uniform_gate_same.jpg) |
