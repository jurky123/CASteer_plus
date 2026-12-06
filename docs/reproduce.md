# 复现与看图

克隆后从仓库根运行。原作者提交固定为 135912a555a8606c01f55843c738cf8062319ed7。准备脚本保留原子模块并在单独副本应用基础补丁。

```bash
git clone --recurse-submodules https://github.com/jurky123/CASteer_plus.git
cd CASteer_plus
bash baseline/prepare.sh
```

实验使用 Linux、Python 3.12、CUDA 12.4、PyTorch 2.5.1、torchvision 0.20.1。FLUX 分解使用 PyTorch 的 CUDA Flash Attention 接口。建议在对应 CUDA 环境安装以下核心依赖。SAM 仅供重建早期三张 Snoopy 配对参考图时使用，模型路径可通过 --sam 指定。[实测软件版本](../results/acceptance/environment.json)

```bash
python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
python -m pip install 'diffusers @ git+https://github.com/huggingface/diffusers.git@f2be8bd6b3dc4035bd989dc467f15d86bf3c9c12' transformers==5.4.0 accelerate==1.13.0 openai-clip==1.0.1 clean-fid==0.1.35 pandas scipy pillow numpy ftfy tqdm datasets matplotlib sentencepiece protobuf
```

将 CompVis/stable-diffusion-v1-4 的 fp16 variant 放入项目 cache 的 Hugging Face 缓存，或允许 diffusers 首次下载。CLIP ViT-B/32、clean-fid Inception 权重由各自库加载。FLUX 实验采用完整发布者权重。以下命令使用归档的逐文件校验清单拉取对应版本。使用者需自行满足模型发布者的访问条件。

```bash
export PYTHONPATH="$PWD"
mkdir -p cache/flux1-schnell
cp results/acceptance/schnell/weight_manifest.json cache/flux1-schnell/file_manifest.json
python reproduction/acceptance/fetch_schnell.py --model schnell
CUDA_VISIBLE_DEVICES=0 bash reproduction/run_sd14.sh
GPU_A=0 GPU_B=1 GPU_C=2 bash reproduction/scale/run.sh
```

顺序先跑 SD 原方法，因为全规模脚本复用其 1,600 张显式 Snoopy 和单独 Mickey 原生图。每轮用 50 对提示；SD 1.4 PNDM 50 步，FLUX.1-schnell 4 步，均为 512×512。每模板以 seed 0 初始化生成器，在同一批抽取 10 份噪声。各组使用相同模板、噪声和批量。运行前准备约 20 GiB 结果空间，模型下载与缓存另计。脚本按完整批次续跑。

每个模型的 per_image.tsv 保存 method/kind/template/draw/prompt/path 和逐图分数，path 相对于该模型结果目录。预览使用 320px WebP，原实验指标来自原尺寸 PNG。每组预览首页含编号总览；在同模型、同规模实验的不同方法间点击同编号即可比较。完整原图可通过生成命令重建；发布版本提供全部 48,000 条评分记录及确定性样本索引。[预览目录](../previews/README.md) · [预览与原 PNG 路径](../previews/manifest.tsv)

纯视觉实验入口为 reproduction/acceptance/visual.py、blank.py、visual_summary.py。它们在空提示下进行反演与干预，评估目标、诱饵和原背景。早期消融和参考制备顺序见[扩展实现](../reproduction/extensions/README.md)与[SD 首轮实验](../reproduction/extensions/sd_first/README.md)。完整 SD3.5 实验使用 reproduction/acceptance/mmdit.py sd35，并预先通过 fetch_schnell.py --model sd35 下载权重。
