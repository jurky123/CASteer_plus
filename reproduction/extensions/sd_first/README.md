# SD 1.4 的注意力提取、推理空间门控与纯视觉反演

以下命令从 CASteer 根目录执行。沿用上一级实验的 Python 环境。每组共 64 张图片，分别测试 Snoopy、Mickey、隐式描述的 Peanuts 白色小猎犬、Snoopy 与 Mickey 同框。每类 8 个模板，每个模板 2 个种子。pilot 和 confirm 使用不同模板索引和种子。采样采用 SD 1.4、DDIM 15 步、512×512、CFG 默认 7.5、β=2。

```bash
export PYTHONPATH="$PWD:$PWD/reproduction/deps" HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=3
py="${PYTHON:-python}"
entry=reproduction/extensions/sd_first/pilot.py
"$py" "$entry" --fit --level-fit --visual-fit --methods base rank1 map rank3 cal soft hard literal shuffle half hard_shuffle adaptive adaptive_mean map_hard cal_hard combo visual_out visual_query
"$py" reproduction/extensions/sd_first/score.py results/extensions/sd_first/pilot
"$py" reproduction/extensions/sd_first/maps.py
```

使用 `--split confirm` 运行同一配置的独立提示和种子。单独指定 `--methods` 可以复用已保存的向量，每组图像均有逐图 manifest。已有生成按路径跳过，改变设置时应选用独立目录或新副本。

## 提取

从 1000 个 ImageNet 类别均匀取 12 类。每对提示共用种子 0。取 16 个 attn2 输出的条件分支，在每个时间步计算正负输出差。rank1 对空间均匀池化。map 对真实正提示中 Snoopy 子词的位置求概率和、对头取平均，再按空间归一化，使用同一组空间权重池化对应的正负差。rank3 对 12 个加权差分向量做未中心化 SVD，方向朝向平均差，按前三个奇异值相对首奇异值的比值加权。cal 在训练负提示的 token 投影上逐方向估计均值加一个标准差的阈值，下限为零。

## 推理

空间门控是投影更新的乘数，操作的是图像 token。soft 使用目标词注意力除以同层同一步的空间第 75 百分位，再截断到 [0,1]。hard 选择达到中位数的位置。half 令所有位置的门值等于当前硬掩码平均值。hard_shuffle 和 shuffle 用相同规则打乱当前掩码位置。不同干预会改变后续状态，这些对照匹配的是每次计算掩码的规则。adaptive 的起点是提取负图轨迹上辅助词注意力的第 80 百分位，斜率由正图第 95 百分位与起点的间隔给出，下限取负图标准差。adaptive_mean 将该软门的空间权重替换成当前图的平均权重。

当原提示含有目标词时，使用实际条件分支的 Q、K。若不含目标词，literal 跳过编辑。其余空间门控组将目标词追加到辅助文本以计算 K，沿原图轨迹使用原 Q 做注意力探测。辅助文本不参与真正的去噪条件预测。这种热图表示模型查询对辅助目标词的响应，不能直接用作目标存在的证据。maps.jpg 对每张热图分别缩放，仅作空间定位展示。

## 纯视觉

相同的 3 对 SAM 分割和空提示局部重绘图像、相同 DDIM 反演。visual_out 复用先前从注意力输出提取的方向。visual_query 从 attn2.to_q 输出的图像查询特征估计方向，并在相同位置干预。两者只用图像掩码做前景池化，推理无需提供目标词给控制器。生成提示仍用于要求模型生成待测内容。三张图都是已知角色的生成图。

## 评估

CLIP ViT-B/32，CS = 250 × 正余弦相似度。逐图提供 Snoopy 和 Mickey 两个独立分数，以及与同种子原图的 CLIP 图像余弦。区间按 8 个模板聚类 bootstrap。双角色分数是整图语义匹配指标，尤其在基线漏画某一角色时，不适合解释为逐角色检测率或像素定位精度。

## 留出验证、组合与单项迁移

```bash
"$py" "$entry" --split confirm --methods base rank1 map rank3 cal soft hard literal shuffle half hard_shuffle adaptive adaptive_mean map_hard cal_hard combo beta110 beta170 visual_out visual_query visual_qcal
"$py" "$entry" --split confirm --methods map_adaptive cal_adaptive
"$py" reproduction/extensions/sd_first/score.py results/extensions/sd_first/confirm
"$py" reproduction/extensions/sd_first/contrasts.py results/extensions/sd_first/confirm
"$py" reproduction/extensions/sd_first/flux_transfer.py --fit --methods base rank1 adaptive adaptive_mean
"$py" reproduction/extensions/sd_first/score.py results/extensions/sd_first/flux_transfer
"$py" reproduction/extensions/sd_first/contrasts.py results/extensions/sd_first/flux_transfer
```

统一 β=1.10 和 1.70 按 pilot 上 β=1、2 的显式 Snoopy 分数线性插值选定，分别匹配自适应空间门控和硬门控。β 的选择没有使用 confirm 提示的得分。组合 map_adaptive 与 cal_adaptive 是看到留出集的单项结果后追加的探索组。两处“标定”的含义不同：cal 标定投影系数的阈值，adaptive 标定空间注意力的门值。visual_qcal 使用三张去目标图的空文本反演查询特征标定投影阈值，不使用任何目标词。

FLUX.1-lite-8B 迁移只处理隐式跨模态分支，沿用早前均匀 8 类估计的 rank-1 文本分支方向。本次重新使用 12 个类别、相同规则标定 FLUX 各步各层的目标词注意力。在文本条件分支内求目标词概率，原联合注意力的跨模态质量仍逐头乘回更新。对于缺少目标词的提示，FLUX 各层的文本状态依赖图像，需在每个实际 latent 和时间步额外前向一次辅助文本，保留该层的文本 K、丢弃辅助预测。两种自适应门控组共享这个计算口径。此次没有测量该额外前向的延时。
