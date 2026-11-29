# 两帧训练启动与调配

## 当前完成状态

截至 2026-11-29，最新 4 epoch 融合仅 NYU seed 2026 完成：12 个头、9,628 步，
完整 Dev 8,801 对、Test 42,024 对均已评分；训练队列停止，seed 42/114 与 TUM 融合未完成。
下面三种子、两数据集命令是完整计划的操作说明，不是已经跑完 72 个头。
旧 5 epoch 运行已归档，不能与新结果混用。
[全部结果与消融](retrospective_20261129/04_fusion_and_ablations.md)。

## 2026-11-25 校准风险与数据划分复核

2026-11-26 补充：[TUM 固定锚点与重新拟合固定倍率的详细失效分析](tum_global_calibration_analysis.md)。两者分别为 0.888994 与 0.886350，34 帧抽查区分过校准、局部误差抵消和严重尺度错误的部分修复；另核实当前 gate 的倍率范围不能精确回退 Raw。

现有冻结候选在放宽风险准入后，两套数据的平均 AbsRel 都可以低于 Raw：NYU 放大 Tail 的三种子指标均值为 0.118148，Raw 为 0.153486；TUM Tail 为 0.239333，Raw 为 0.242789。TUM 的录制配对区间仍跨零，且 δ1 从 Raw 的 70.511% 降至约 64.285%，因此不能概括为所有指标或统计显著性上的全面改善。门限敏感性仅分析现有候选，没有修改准入、模型或划分。

划分审核覆盖实际 manifest 的 RGB/GT 引用、前后帧、物理房间／录制、文件实体、TUM 时间戳、开发折和拟合来源：343,406 个引用文件均存在，无跨 split 的同路径／同文件实体；每段首、中、末共 1,800 张 RGB 解码校验未发现跨 split 的完全重复图像。内容校验是抽样，不是所有图像的像素级去重。12 个 gate 的特征标准化均值和标准差与有效训练帧重新计算结果完全一致。

| 数据集 | 实际 train/dev/test 分组 | 去重 train/dev/test RGB 帧 | 审核结论 |
| --- | --- | --- | --- |
| NYU H5 | 196 / 49 / 215 个物理房间 | 38,729 / 8,855 / 42,264 | 三者房间、录制、RGB、GT 均不交叉 |
| TUM | 38 / 9 / 33 段录制 | 61,792 / 18,776 / 48,284 | 录制与帧不交叉，但物理场景共享 |

NYU 配置声明 198 个训练房间，`bedroom_0010` 与 `office_0000` 无实际 H5 帧对；这是覆盖差异，不是跨 split。旧静态 MAT 校准 ID 213–216 的 `office_0000` 标签对应原始 `nyu_office_0/1`，仍只位于训练侧；当前 H5 gate 的固定倍率和训练统计实际来自上述 H5 train，不复用静态全 795 图拟合。

TUM 的 33 段测试录制全部在普通集中有去掉 `_validation` 的同名对应，其中 26 段对应 train、7 段对应 dev。时间戳不重叠，33 对同名录制的时间区间均不重叠，最近相隔约 13.2 秒；RGB 抽样确认相同桌面、物品和人物等布景。它是留出录制，不能作为未见物理场景的测试来解释，33 段也不代表 33 个独立物理场景。

[结构审核](video_split_audit_assets/structural.json) · [文件实体审核](video_split_audit_assets/file_identities.json) · [解码内容抽样](video_split_audit_assets/content_checksums.json) · [训练统计复核](video_split_audit_assets/train_normalization.json) · [门限敏感性](video_split_audit_assets/threshold_sensitivity.json) · [审核输入哈希](video_split_audit_assets/audit_inputs.json)

![TUM 普通录制与 validation 录制的相同布景对照](video_split_audit_assets/tum_recording_pairs.jpg)

正式测试已经被查看；此后据其表现放宽 P95 或重选强度，会让测试结果参与政策选择。应保留原冻结主方案，将这次结果标为事后敏感性分析。此审核覆盖本项目新增校准／融合的数据使用，不证明外部发布的冻结前端预训练集与测试场景完全无交集。

NYU H5 和 TUM 各跑种子 2026、42、114。每组复用同种子的 7 参数 Mean 和 Tail gate，再用共享输入训练 12 个融合 head。Mean 采用开发集冻结的 epoch 和强度，作为融合消融；Tail 沿用原冻结准入和回退。全局倍率按数据集拟合一次。融合跑 4 个 epoch，每轮打乱并完整遍历训练帧对。每个有效 batch 优先混合不同录制，最后一个短 batch 按实际帧对数归一化。默认有效 batch 16 时，NYU 每个 head 共 9,628 步，TUM 每个 head 共 14,912 步。融合默认使用 FP32、学习率 `1e-4`、microbatch 8、累积 2 次。

## 低容量视频校准实验

NYU H5 和 TUM 各自拟合一个只读取冻结预测深度的 7 参数残差头，分别比较均值损失和带 CVaR 的尾部损失。训练使用完整去重帧，开发集按物理房间或录制分三折。先锁定强度和是否回退，再读取正式测试帧打分。新实验沿用已有固定加权中位数倍率。

```bash
export PYTHONPATH="/home/hjr/Documents/Projects/Homework-AIAA3201/Proj/src${PYTHONPATH:+:$PYTHONPATH}"
python -m explore_b.video.run fit-low-capacity-gate --dataset nyuv2 --seed 2026
python -m explore_b.video.run fit-low-capacity-gate --dataset tum --seed 2026
```

原命令追加 `--resume` 可恢复完整特征块、轮次和评分块。三路供数优先使用现有测速，缺少对应测速时先自动测量。每组产物位于 `Proj/outputs/explore_b/video_calibration_low_capacity/<dataset>/seed_2026`，包括 `dev_selection.json`、`low_capacity_gate.pt`、`summary.json` 和逐帧 CSV。两帧融合可通过 `load_low_capacity_gate` 加载冻结倍率函数。

## 启动

训练种子控制 gate 与融合 head 的初始化，以及训练帧和帧对每一轮的抽取顺序与组批。每轮完整遍历固定训练 split 的样本。开发与测试使用固定清单，当前融合 head 和两种 gate 都没有 Dropout。

在已激活的项目 Conda 环境中执行。以下函数中的每个阶段也可以单独复制。一次只执行你现在需要的调用。

```bash
export PYTHONPATH="/home/hjr/Documents/Projects/Homework-AIAA3201/Proj/src${PYTHONPATH:+:$PYTHONPATH}"

video() { python -m explore_b.video.run "$@"; }

video fit-scale --dataset nyuv2
video fit-scale --dataset tum
```

融合训练和评测直接读取 `video_calibration_low_capacity/<dataset>/seed_<seed>` 下的 `low_capacity_gate.pt` 和 `fit_state.pt`。缺少产物时运行 `fit-low-capacity-gate`，已完成的种子可以直接启动融合。

每个数据集在相同本机设备、DGX 配置、microbatch 及预取深度下只需测一次训练路线。测速会在内存中运行完整融合更新，使用训练帧对，写出 profile。隔离路线各测三轮 128 帧对，再用 256 个独立帧对验证调配。

```bash
video profile --phase train --dataset nyuv2 --seed 2026 --device cuda:0 --dgx Dgx-e --microbatch 8 --grad-accum 2
video profile --phase train --dataset tum --seed 2026 --device cuda:0 --dgx Dgx-e --microbatch 8 --grad-accum 2

train_video() {
  video train --dataset "$1" --seed "$2" --device cuda:0 --dgx Dgx-e --lr 1e-4 --microbatch 8 --grad-accum 2
}
train_video nyuv2 2026
train_video nyuv2 42
train_video nyuv2 114
train_video tum 2026
train_video tum 42
train_video tum 114
```

每个数据集的第一组融合冻结后，可用该组在开发集测评测路线。同样的设备设置、预取深度和评测 batch size 可以跨种子复用。用下面的调用分别启动 held-out 评分。

```bash
video profile --phase evaluate --dataset nyuv2 --seed 2026 --device cuda:0 --dgx Dgx-e --batch-size 8
video profile --phase evaluate --dataset tum --seed 2026 --device cuda:0 --dgx Dgx-e --batch-size 8

eval_video() {
  video evaluate --dataset "$1" --seed "$2" --device cuda:0 --dgx Dgx-e --batch-size 8
}
eval_video nyuv2 2026
eval_video nyuv2 42
eval_video nyuv2 114
eval_video tum 2026
eval_video tum 42
eval_video tum 114
```

## 连续尺度残差实验

`video fit-residual --dataset nyuv2 --seed 2026 --epochs 10` 从该数据集的固定倍率起步。残差以固定倍率为中心，在对数空间内镜像原候选的最大偏移并用 tanh 约束，允许增大和减小倍率。训练直接优化最终深度的逐帧 AbsRel，另加 `0.01 × |log 倍率残差|`。此入口单独保存到数据集和种子下的 `scale_residual_plateau`，可用 `--resume` 从完整 epoch 恢复。残差优化使用 AdamW，初始学习率 `1e-4`、weight decay `1e-2`、全局梯度范数上限 `1.0`。验证 AbsRel 相对最优值未改善至少 `2e-4` 时学习率减半，最低 `1e-5`。连续 3 轮未刷新最佳 checkpoint 时提前停止。每轮记录学习率、裁剪前平均梯度范数和裁剪比例。

现有开发组按固定种子划分，用于选择 epoch、校准残差强度和独立复核。固定基准倍率沿用此前的尺度报告。强度在 `0 / 0.25 / 0.5 / 0.75 / 1` 中选择。若独立复核中相对固定倍率的房间或录制配对 bootstrap 区间上界未低于零，或逐帧 AbsRel 增量的 P95 高于 `0.005`，输出强度为零。该入口完成单帧残差评估，结果存于 `residual_selection.json`，并不启动两帧融合。

## 查看进度

五个入口在终端显示 tqdm。尺度拟合显示两遍训练扫描和开发评分，gate 显示 epoch 与批次，融合训练显示优化器步和各次验证，路线测速区分冷读、热读和混合路线，held-out 按已提交帧对显示进度。

在 GNU screen 中设置 `AIAA_PROGRESS_TTY=1`，再把标准输出和标准错误重定向到日志文件。ASCII tqdm 直接写到该会话的终端，TensorBoard 持久化进度和指标。

在项目 Conda 环境启动 TensorBoard。自定义了 `--output-root` 时，将下述 `--logdir` 指向该目录下的 `tensorboard`。

```bash
tensorboard --logdir /home/hjr/Documents/Projects/Homework-AIAA3201/Proj/outputs/explore_b/video_fusion/tensorboard --port 6006
```

浏览器打开 `http://localhost:6006`。运行按数据集、种子和阶段分组，显示倍率及开发集指标、两个 gate 的 loss、12 个融合 head 的 loss 和验证 AbsRel、路线耗时与吞吐、显存、评测进度与最终指标。每次启动单独写一条 TensorBoard 记录。用 `--resume` 时，横坐标从恢复后的 epoch、优化器步或已提交帧对继续计数。

## 自定义设备与恢复

- 视频深度和 Farneback 光流现使用 `/media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video`。旧默认路径已解析到该处；后续命令显式传 `--cache-root /media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video`。供数测速按解析后的缓存路径保存，换盘后使用新路径重测。
- 本机 GPU 用 `--device cuda:0`，远端用 `--dgx Dgx-e --remote-device cuda:0`。DGX worker 通过 SSH 接收本次代码并在临时目录运行，复用远端项目里的依赖、UniDepth 源码和权重。远端项目位置与 Python 可用 `--remote-project` 和 `--remote-python` 覆盖。三条路线共用本机核验的 Farneback 场，DGX 评测在远端负责 UniDepth 和所有融合 head 的整批推理及评分。
- `profile --routes cache local` 只测本机的两条路线。手动设置路线时，`train` 或 `evaluate` 可直接指定 `--route-weights cache=0.6,local=0.1,dgx=0.3`，数值会归一化。使用 `--route-weights cache=1` 可只读现有缓存。自动评测路线把传输时间计入整批完成时间，在相邻录制段间尽量延续设备分配。
- 用 microbatch 16 时，对应组的 `profile --phase train` 和 `train` 都传 `--microbatch 16 --grad-accum 1`，有效 batch 仍为 16。切换 microbatch 或学习率开始新组时使用另一个 `--output-root`，并使用该目录下对应的尺度和 gate。
- Ctrl+C 后对原阶段追加 `--resume`。gate 从最近完整 epoch 恢复，可用 `--epochs` 调整总目标。融合从最近落盘的全组更新点恢复，评测重用已经提交的完整 batch。恢复融合时保持优化器配置一致，可以改路线比例。评测用原有 batch size 和路线设置继续写同一结果目录。

```bash
video train --dataset nyuv2 --seed 2026 --device cuda:0 --lr 1e-4 --microbatch 8 --grad-accum 2 --route-weights cache=1 --resume
video profile --phase train --dataset nyuv2 --seed 42 --device cuda:0 --microbatch 16 --grad-accum 1
video train --dataset nyuv2 --seed 42 --device cuda:0 --lr 1e-4 --microbatch 16 --grad-accum 1
```

## 产物与口径

输出根目录为 `Proj/outputs/explore_b/video_fusion`，包含每个数据集的 `scales.json` 和 `profiles`、每种子的 `fusion_frozen.pt`、开发集选型记录及训练性能。每次 held-out 评测目录有 `summary.json` 和按 batch 的逐对记录。Gate 拟合和融合的训练、验证均使用有序预取。训练路线报告保留冷读、热读和实际磁盘读量。底层存储的冷读差异未测到时，可以从 `cold_storage_verified` 识别。

AbsRel、RMSE 和 δ1 对有有效 GT 的帧逐帧等权。报告保留全部帧对 ID，另列有效 GT 与时序像素覆盖率。时序误差对齐相邻两次因果预测，并减去对应 GT 的 log 深度变化。每个预测仍只使用自己的当前帧和前帧。原始深度、校准对照、Farneback 规则基线及 12 个 head 共 19 个设置。对原始和同分支仅校准的比较按 NYU 物理房间和 TUM 录制做配对 bootstrap。

融合训练复用每步更新前的当前帧预测计算 AbsRel、RMSE 和 δ1，并记录批次与每轮汇总。开发集每 1,000 步在固定子集计算三项指标，结束后对候选 checkpoint 做全量开发集评分，按 AbsRel 冻结。冻结后使用同一评分口径执行 held-out test。

### 低容量 gate 的种子对照与强度消融

每个数据集独立执行，以下命令中的 `dataset` 取 `nyuv2` 或 `tum`。额外种子在同一分组划分上单独拟合。放大版复用各自已保存的模型，开发强度搜索扩到 `2.0`，最终倍率仍受原边界约束，沿用原尾部门槛。三个种子和两种强度方案冻结后，联合评测只遍历一次原像素并同时计算 Raw。

```bash
for seed in 42 114; do
  video fit-low-capacity-gate --dataset "$dataset" --seed "$seed" --defer-heldout --resume
done
for seed in 2026 42 114; do
  video fit-low-capacity-gate --dataset "$dataset" --seed "$seed" --max-strength 2 --defer-heldout --resume
done
video evaluate-low-capacity-gates --dataset "$dataset" --seed 2026 --resume
```

联合结果位于各数据集的 `seed_comparison/summary.json` 和 `seed_comparison/heldout_frames.csv`。报告区分开发阶段选出的研究候选与实际启用的方案。
