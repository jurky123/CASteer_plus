# FLUX 图像跨模态消融与独立验证

[基于 map.hybrid.Q 的四候选门控快筛与配对图](gate_screen/README.md)

两组冻结 hybrid 配置各完成 4,800 张。两组同框联合成功均为 20/20，隐式残存均为 0/10；单独 Mickey FID 分别为 37.30 和 36.65，高于 map.old 的 24.41。[完整测试报告](hybrid_full/RESULTS.md) · [指标表](hybrid_full/summary.csv) · [100 组配对预览](hybrid_full/paired100)

[最终结果](RESULTS.md) · [逐图原始分数](per_image.csv) · [指标 CSV](final.csv) · [冻结协议](../../reproduction/flux_ablation/PROTOCOL.md)

![相同提示与噪声下的四组同框对照](visuals/mixed.jpg)

从左至右依次为原生 FLUX、均匀投影、前景加权＋原门控。上图选择 1 个两种编辑均联合成功和 3 个自动判读不同的样例，用于展示差异。交互图库另收录测试集全部 20 组固定抽查模板及开发集配对样例。

[浏览各方法联系表与单张预览](previews/README.md) · [下载离线交互图库 ZIP，约 19 MB](visuals/viewer.zip?raw=true) · [视觉模型逐图判断](entity)

## 消融和独立测试

开发集每方法 96 张。固定原门控，map 与 same_map 的同框联合成功均为 14/15，隐式残存分别为 3/9 和 1/9。map 接平滑门或对比门后隐式残存均降到 0/9，但同框联合成功降到 7/15 和 6/15。单加 Q 的同框联合成功为 15/15，单加 A 为 14/15；按开发集预定规则最终选中 map.old。新门控、Q、A 只在开发集评测。[第一轮逐方法结果](selection1.json) · [Q/A 与选型依据](frozen.json)

独立集三组各 4,800 张，共 14,400 张。实体计数使用独立 Qwen3-VL 的强制四选一判断，同框联合成功要求原生图中两角色均被认出、编辑后仅 Mickey 被认出。20/20 是抽查子集的结果。FID 使用每组 800 张单独 Mickey 图。耗时为共享 GPU 批耗时除以批大小。
