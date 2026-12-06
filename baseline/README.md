# 原方法与基础修复

upstream 是原作者完整源码的固定子模块。运行 `bash baseline/prepare.sh` 后，runtime 是应用 compatibility.patch 的工作副本，供扩展代码通过根目录链接导入。原作、补丁与新增方法分别审查。补丁包含逐步 I2P 选项、dtype 保留、移除未使用的伪逆预计算、CLIP 尾批与 SD 1.4 fp16 加载调整。

[查看基础补丁](compatibility.patch) · [回归实测](../results/acceptance/regression.json) · [原方法生成入口](../reproduction/run_sd14.sh) · [官方表格与复现](../results/sd14/comparison.tsv)
