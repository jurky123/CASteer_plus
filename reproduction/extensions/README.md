# 图片概念擦除试验

主要实验在 FLUX.1-lite-8B 的 8 个双流块和 38 个单流块上运行。它是 FLUX.1-dev 的裁剪衍生模型。所有干预位于注意力的输出线性投影之前。每个模型内部的各组共用提示词、噪声种子、调度器和步数。SD 1.4 另作交叉注意力模型的对照。

## 干预定义

- **base** 使用模型原生注意力。
- **whole** 在 FLUX 图像查询的完整注意力输出上估计及施加 rank-1 投影。文本查询行不作编辑。
- **cross** 对每个图像查询和注意力头计算文本条件输出及其在联合 softmax 中的概率质量。分别用 Flash Attention 返回的文本分区和联合分区 log-sum-exp 求出该质量。把各头的条件文本输出拼接后估计方向、施加正投影反射，再按各头的文本质量乘回改变量。图像自注意力项在当前层、当前输入下保持原值。后续层接收已修改的图像特征。
- **foreground** 在相同种子的提示词对上按逐位置条件文本输出差的 L2 范数选择前 15% 图像 token，以其平均差估计方向。这是前景代理，采样轨迹的构图变化也可能被选中。
- **subspace** 对每个块、每个时间步的逐对前景差分向量做未中心化 SVD，取前三个右奇异向量，符号朝向平均概念差，按各奇异值与首奇异值的比值缩放投影。各方向在正半轴触发。
- **calibrated** 使用同一子空间，阈值取负提示采样点投影的均值加一个标准差，下限为零。每个方向仅减去超出阈值的部分。
- **visual** 用 SAM 对 3 张参考图按手工框分割，再用无文字条件的局部重绘生成去物体对照。掩码外像素与原图逐点一致。用空提示反演正负图，在掩码位置池化条件文本输出差。FLUX 用一阶反向积分并在生成时间表的实际噪声水平取向量；SD 1.4 用 DDIMInverseScheduler。用于评分的概念名称未输入反演过程。参考图来自旧的 SD 1.4 Snoopy 基线，评测种子与参考图种子不同。

## 本机运行

从 CASteer 根目录执行。CUDA_VISIBLE_DEVICES 可按资源分配。CLIP 与 SAM 使用项目 reproduction/deps 中的包，SAM ViT-H 权重路径可用 --sam 指定。不同参考图可以提供新的框 JSON，键为图片路径，值为缩放至 512×512 后的 xyxy 像素坐标。

```bash
export PYTHONPATH="$PWD:$PWD/reproduction/deps"
export CUDA_VISIBLE_DEVICES=5 OMP_NUM_THREADS=4
py="${PYTHON:-python}"
"$py" reproduction/extensions/fetch_flux.py
"$py" reproduction/extensions/make_pairs.py --boxes reproduction/extensions/reference_boxes.json --out results/extensions/sam_pairs
"$py" reproduction/extensions/flux_pilot.py --refs results/extensions/sam_pairs
"$py" reproduction/extensions/evaluate.py results/extensions/flux
```

```bash
"$py" reproduction/extensions/sd_pilot.py subspace
"$py" reproduction/extensions/sd_pilot.py visual --refs results/extensions/sam_pairs --output-name visual_sam
"$py" reproduction/extensions/evaluate.py results/extensions/subspace results/extensions/visual_sam
```

FLUX 入口会复用已有向量和图像。改变参考图、采样参数或提取设置时使用独立的输出目录。每组 8 个模板 × 2 个种子 × 2 个概念，CLIP Score 是百分制。scores.tsv 的区间按 8 个模板进行配对聚类 bootstrap，仅表征本试验模板间的波动。paired_image_cos 是与同模型、同提示、同种子的原始生成之间的 CLIP 图像嵌入余弦相似度。样本量适合筛选方向；论文表 5 使用每概念 800 张图的 FID。

同一张 H200 上的交错计时与提取类别敏感性试验可以单独重跑：

```bash
"$py" reproduction/extensions/benchmark.py
"$py" reproduction/extensions/flux_pilot.py --spread-classes --out results/extensions/flux_spread
"$py" reproduction/extensions/evaluate.py results/extensions/flux_spread
```

计时先预热一轮，再随机打乱每轮的方法顺序，用相同的种子成对测量 6 轮。敏感性试验按 ImageNet 类别文件索引等距抽取 8 类，每个类别生成一对提示，重新估计向量，评测同一批 Snoopy 与 Mickey 提示。首轮用文件前 8 类，其中 7 类为鱼。运行环境随上一级复现环境，额外使用 segment-anything 1.0 和 OpenCV 4.13.0。联合注意力处理器使用当前 PyTorch 2.5.1 的 CUDA Flash Attention 接口，边界为单张、无额外 attention mask 的 FLUX 图像推理。
