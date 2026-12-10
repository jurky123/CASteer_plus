# FLUX 图像编辑协议

**当前主线**：A 已退出。运行 Hybrid 开发集追加验证使用下方命令；原开发/独立验证为历史冻结实验。

```bash
source reproduction/acceptance/env.sh
"$py" -um reproduction.flux_ablation.hybrid_queue
"$py" -m reproduction.flux_ablation.hybrid_report
```

## 首轮预注册（历史）
固定 FLUX.1-schnell、512 像素、4 步、β=2、只改联合注意力的文本贡献。比较 map 与 same_map，不预设同 latent 更优；比较旧 adaptive 与无需探测的平滑、对比门。Q 为拟合图对质量权重，A 为低强度具名 Mickey 区域的原生 latent 回混。保留 rank-3、投影软阈值为未来单独消融；本轮不运行这两项或纯视觉、视频。门控校准控制编辑位置，不修改 rank-1 投影公式。
用 50 对原提示拟合，8 个新模板 × 2 份噪声 × 6 类作为开发集。先做 2 种提取 × 3 种门及原生、uniform、旧 adaptive、固定前景无门对照。在开发集第一轮胜者上做 Q/A 2×2。使用同模板同噪声的原生参照；优先控制同框 Mickey 偏差，再考察显式、隐式、同框 Snoopy 和单独 Mickey 偏差、非目标图像保真。按六项相对 map+旧门的最差标准化退化、平均退化排序，尺度依次为 1,1,1,0.5,0.5,0.01；同分优先少模块。不用测试集调参。另做隐藏方法名的实体目视复核，原生出现实体才计入相应分母。最终在独立的 80 模板 × 10 噪声 × 6 类上各跑一次冻结候选、原版分解 uniform、map+旧门和原生，对照去重。报告 CLIP、Mickey clean-FID、耗时；把六项点估计与实体复核分开。

评价规则补充（首批开发图生成前冻结）：独立 Qwen3-VL-8B-Instruct 逐图匿名四选一，记录 logits。先最小化相对 map.old 在原生可见样本上的最大比例退化（三项为同框联合成功、同框 Mickey 存活和隐式 Snoopy 残存），再用前述六项连续指标破同分。分母为零时跳过对应约束并披露。开发集四类每张均判，最终每四个模板抽一个，每模板取第一份噪声，四类共 80 张/方法。机器实体判读和人工盲评分开。先筛旧门/平滑门/对比门与 map/same_map，再对胜者试 Q、A；保留旧 uniform/adaptive 和无门对照。强度 β 固定。A 只在出现 Mickey token 时在 4 步中的中间两步按其 native 注意力软区域以 0.25 回混；不声称可保护任意未具名实体。最终测试结果和缩略图与选择隔离。

## 自动调度与交付
在 CASteer 根目录运行 bash reproduction/flux_ablation/start.sh。当前主机使用持久 tmux 会话 casteer_flux_ablation。每 30 秒读取 nvidia-smi 及 Slurm 作业；排除 Slurm 预留卡，在可共享卡中按当前剩余显存从多到少派发。初始准入门槛（含余量，非实测峰值）为拟合 44 GiB、开发生成 40 GiB、最终生成 48 GiB、实体判读 24 GiB、FID 6 GiB。遇到 CUDA OOM 的任务等待至少 60 秒，将下次准入门槛增加 4 GiB。GPU UUID 固定派发，GPU 锁、三把全局槽位锁和任务锁由子进程继承。成功批次保存后才确认，重启时跳过已完成批；失败任务最多尝试三次，同一错误持续时保留日志并停止，避免耗尽算力。终端退出不影响 tmux；主机重启需重启启动脚本。
results/flux_ablation/queue_status.json 是最近心跳；dispatch.log 与 logs/ 为运行记录。阶段选择、最终数据、报告依次写入 selection1.json、frozen.json、final.csv、RESULTS.md；匿名抽查图和编号对照在 review/。预先没有人工标签，自动队列的选型使用匿名视觉模型判读，不将其称作人工标注。rank-3 与投影软阈值如未来恢复，应分离两个因素，并在多态概念和近域负样本上校准与验证。

## 当前主线更新：Hybrid 开发集验证
从本次起彻底移出 latent 回混 A 的生成与选型入口；早期含 A 的输出仅供历史复核。开发集沿用 8 模板 × 2 噪声 × 6 类。hybrid 在实际提示含完整 snoopy token 时使用原始文本注意力门，否则用既有 smooth 特征门；两路均禁止辅助探测。固定方向、已有 Q 权重、门阈值、β 和生成参数。两种 hybrid 与 uniform.off、map.old 在相同工作进程、相同模板和噪声下轮换渲染，按图像数比较同步采样耗时。补齐同开发集的独立短语 Probe、fusion 及已标定 70% 保留方向投影 P 对照。Rank-3、投影软阈值、纯视觉仍按要求暂缓。此次是已观察过开发集的定向验证，独立大规模测试集不用于选型。

另用开发模板 0 在单张共享卡上，预热后按提示类别轮换四种主要方法，批大小 10，六类各一批；按同一秒/图口径对照以往约 0.8 秒/图的批大小条件。该项仅计时，不参与实体分数或选型。
原计划的 A1/D 接入注意力再做两个针对性对照：smoothunion / contrastunion 在真实文本含目标词时将原生空间注意力和特征证据取平滑并集，否则直接使用特征证据；两者均移除辅助前向、early boost 和能量放大。A1 是旧计划编号，与已删除的 latent 回混 A 无关。
