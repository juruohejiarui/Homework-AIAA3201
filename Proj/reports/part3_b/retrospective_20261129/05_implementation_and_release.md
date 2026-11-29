# Explore B 实施演变 复现与成果发布

## 设计演变与已纠正的问题

早期Explore A使用DA-V2相对逆深度、纯凸融合及RAFT/Farneback。Oracle提示相邻帧误差高度相关、候选区间外目标很多，纠偏的潜力远大于纯平均；后续Sintel和KITTI论文协议核查又表明输入片段、GT、对齐和聚合不可混用。转向B后以冻结UniDepthV2的米制深度为主线，保留A中共享前端、几何可用域、blend/reset监督和两帧结构思想，旧A结果不计入本报告的米制排名。

实施中经历了以下实质变化：

1. 从NYU MAT借倍率改为H5训练侧独立拟合；KITTI以697离散Eigen图做静态对照，NYU H5/TUM做视频，避免把离散benchmark当成所有视频帧。
2. 静态第一轮直接软混合常退化为保守缩放；第二轮以代价预测、同强度、打乱、冻结特征和空间均值消融检验分配能力。KITTI缺失latent补跑后统一合并代码、配置、72个checkpoint及353558条逐图记录，旧目录删除。
3. 视频CNN gate后期过拟合，早期最优也弱于固定；给现有预测加阈值未解决跨房间问题。连续残差曾碰到锚点下界导致负修正梯度失效，改为对称log残差后又出现train下降/dev上升。
4. 加强正则、降低lr、plateau、梯度裁剪控制后期退化，但strength=0表明验收仍不能支持跨房间风险。随后降到六维统计/七参数Mean与Tail，通过全训练帧预提取小表降低容量和运行量。
5. Raw-aware双基线全部always_raw，按后续决定删除；融合入口一度误调用早期CNN/spatial gate，已停止并改为复用七参数Mean/Tail。当前12分支不能继续用image_gate/spatial_gate的旧名称解释。
6. 初始融合3e-4/10epoch的进度已退役；1e-4/5epoch旧轮在11000步有11/12头dev劣于此前最优，train仍下降，支持后期过拟合。该轮归档后从零跑4epoch，本轮只完成NYU2026。不是从旧11000步“续成”9628步。

对这些变化的判断必须区分实现错误、表达范围、输入信息、训练过拟合与开发验收：下界死区应先修实现；depth-stat近邻却需要相反尺度应补信息；过拟合不能靠继续训练；严格P95拒绝研究候选不等于候选完全无平均收益。

## 共享计算与两种调度

每数据集/种子是一次成组训练，六校准输入×两个U-Net共12头；组内共享RGB、独立冻结深度、双向Farneback及几何准备，逐头前向反传及时释放图，各自优化器独立。默认FP32、microbatch8、累积2，12个头同时保留计算图会造成不必要显存压力。共享输入不代表12个网络计算被合并为一次。首次路线测速曾消耗随机数并影响初始化，实施中已修复；同一种子是否复用profile不应改变模型初始化。

训练优化在本机，cache/local/DGX只供给冻结组件；评价可把包含所有head推理与评分的整批任务直接交给DGX，避免传回大中间张量。Host为路线建立有界有序预取；三路使用相同数据和模型接口，传输方式不同。DGX通过SSH接收本次代码包，在临时overlay复用远端权重和依赖，不要求远端checkout恰好更新。

单路线时间不能直接作为静态百分比：cache和local竞争同一块本机GPU，CPU、磁盘、网络还有共享瓶颈。训练与评价分别建立profile，用随机样本和文件缓存驱逐观察冷读/热读，解资源分配并用混合批次验证；未观察到真实磁盘冷读时标注cold_storage_verified，不能将Linux页缓存命中当作盘速。

当前正式NYU测试实际提交cache35811对、DGX6213对，合计42024；local并未实际提交。profile中三个权重都是1是调度输入，不是最终各占三分之一。当前测试批次平均吞吐约cache12.78对/批次秒、DGX2.36，不能把两个数相加当成端到端墙钟吞吐。

## 缓存与进度

视频缓存统一使用 `/media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video`。旧默认路径现解析到该处；后续命令显式传该路径，profile身份也记录解析后路径。数据集与缓存不进入普通Git。

ASCII tqdm通过screen的终端输出，显式ascii=True；AIAA_PROGRESS_TTY=1时进度条直写/dev/tty，普通文字与警告可单独存log，TensorBoard记录训练步/损失/dev指标/评价阶段进度。聊天无需逐批复读终端进度，阶段完成和异常应优先报告。

本轮新评测约262MiB、超过1.3万个文件，主要是Dev1280个batch、Test6110个batch和6110个timing JSON；普通文字log不足2KiB、两个TensorBoard约160KiB、HTML约20KiB。整个outputs曾测得约35.95GiB，主要28.35GiB为静态预测缓存，而非文字日志。打包压缩保留全部非缓存数值即可，源目录本次不清理。

## 冻结评价复现

在Proj目录、项目Conda中运行，只做冻结Test：

```bash
export PYTHONPATH=src
python -m explore_b.video.run evaluate --dataset nyuv2 --seed 2026 \
  --batch-size 8 --resume \
  --cache-root /media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video
```

已有profile/冻结文件齐全时复用；不调用train。更换batch size、路线身份或权重会生成不同结果身份，不应直接混合原batch。Ctrl+C后同参数resume重用完整批次；训练恢复另外要求优化器/预算一致。默认命令可能自动测速，测速训练阶段会在内存执行更新，因此纯评价只调用evaluate。

统计复核不需要重跑前端：从batches/*.json取每行group和scores，分别逐帧平均；以房间为单位抽样2000次、seed2026，帧权统计为抽中各房间差值总和/抽中帧数，房间等权统计为各房间平均差的均值。P95对逐帧差直接取quantile(.95)。Dev中mixed_only/correction_only输出已保存在batches，无需再次推理来重建报告。

## Release 范围与恢复

用户授权发布 `Proj/outputs` 中缓存之外的其他内容。范围包含Explore B及该根下其他现有非缓存成果，保留普通逐样本预测结果、模型权重、优化器、日志、审计回执、图和既有压缩包，不按体积任意丢弃。

打包器 `Proj/maintenance/package_outputs_release.py` 不跟随符号链接；排除名为cache、.cache、latent、tables、__pycache__、node_modules的目录。这里latent与tables是可复用特征/代价缓存；cache_audit是审计证据，保留。外部数据集/依赖链接只在排除清单记录目标，不把链接指向的数据集或node_modules发布。报告引用的逐图结果和frozen文件均保留；已删除的历史双基线原始产物不可能由本次打包补回。

所有普通文件逐一记录SHA-256，tar流压缩后切成512MiB资产，每份和manifest另有SHA256SUMS。GitHub每资产须小于2GiB，分卷满足该限制，见[GitHub官方Release说明](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)。包在outputs外生成，避免递归打包自身；源文件在读取前后变更会终止打包。

```bash
# 下载同一Release全部分卷、OUTPUTS_MANIFEST.json和SHA256SUMS后
sha256sum -c SHA256SUMS
cat outputs-no-cache.tar.gz.part-* | tar -xz -C /path/to/repository
```

解压路径保持Proj/outputs，不包含外部缓存。推理复现仍需另行准备合法获取的数据集、冻结前端权重和Data盘缓存；统计复核可直接使用已发布逐样本输出。来源对话的全文只在本地读取，本次Git和Release发布的是实验整理，不发布完整聊天转录。
