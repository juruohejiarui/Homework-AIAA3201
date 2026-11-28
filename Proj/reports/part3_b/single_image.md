# Part 3 单图米制尺度校准

NYU MAT 与 KITTI Eigen 分别拟合各自的全局标量。拟合和选择使用开发侧标签，冻结后再在测试侧报告原始与校准结果。推理仅输入 RGB。

## NYU MAT

使用冻结的 UniDepthV2 ViT-S/14 和 FP32。按场景把官方 795 张开发图分成 654 张拟合图和 141 张验证图，在 median、log bias 和 relative L2 中按验证集 AbsRel 选择。选中 log bias 后，用 795 张图重估并冻结尺度 `0.9310466963`，乘到每张官方测试图的预测深度上。评测使用 654 张官方测试图的 filled depths，范围 0.001–10 m，采用 Part 1 相同裁剪和逐图等权。

| 654 张测试图 | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |
| --- | ---: | ---: | ---: |
| 原始预测 | 0.129425 | 0.423729 | 0.875653 |
| 中位数尺度 | 0.103003 | 0.388024 | 0.900662 |
| 冻结 log bias 尺度 | 0.102643 | 0.388556 | 0.900185 |

在项目 Conda 环境下从仓库根目录运行。

```bash
PYTHONPATH=Proj/src python -m explore_b.static.nyu_mat
```

[NYU 配置](../../configs/explore_b/nyu_mat.json)指定输出目录。2026-11-18 重跑的逐图预测哈希与前次逐张一致，本次结果在 `outputs/explore_b/nyu_mat_20261118/test.json`。

## KITTI Eigen

固定 697 张测试图，覆盖 28 个完整隔离的 drive。其余 drive 中固定 44,790 张拟合图和 9,148 张验证图。项目口径使用单帧 LiDAR 投影到相机 Z、Garg crop、0.001–80 m 及逐图等权。使用公开通用 ViT-L 全量跑了原图和作者数据加载器的底部居中裁剪两种输入，两者均使用项目的 LiDAR GT。原图输入的上游默认分辨率与 level 9 给出相同结果。

| ViT-L 设置 | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |
| --- | ---: | ---: | ---: |
| 论文表 VI，KITTI Eigen 微调 | 0.03730 | 1.7100 | 98.90% |
| 公开权重，原图 | 0.09828 | 4.0804 | 92.10% |
| 公开权重，底部居中裁剪至 352×1216 | 0.09984 | 3.8067 | 92.91% |

表 VI 尚未复现。公开模型库提供通用 ViT-L，训练脚本说明只支持 V1，KITTI 加载器读取作者打包的 HDF5 标注。继续对齐表 VI 需要微调权重或可执行的 V2 微调配方，以及对应的标注版本。 [论文表 VI](https://arxiv.org/html/2502.20110v2#S4) · [官方模型库](https://github.com/lpiccinelli-eth/UniDepth#model-zoo) · [训练脚本说明](https://github.com/lpiccinelli-eth/UniDepth/blob/main/scripts/README.md) · [KITTI 加载器](https://github.com/lpiccinelli-eth/UniDepth/blob/main/unidepth/datasets/kitti.py)

```bash
PYTHONPATH=Proj/src python -m explore_b.static.kitti_eigen --inspect
PYTHONPATH=Proj/src python -m explore_b.static.kitti_reproduction
PYTHONPATH=Proj/src python -m explore_b.static.kitti_reproduction --upstream-crop
```

[KITTI 基线配置](../../configs/explore_b/kitti_eigen_reproduction.json)固定公开权重。结果保存在 `outputs/explore_b/kitti_eigen_public_vitl14/`。

### 公开 ViT-L 的尺度校准

沿用公开 ViT-L 原图基线，使用 KITTI 已整流的 RGB、FP32、level 9 和相同评分口径。训练和验证在每个 drive 的每路相机内，以首个有效源帧为起点，每 5 帧保留一帧。抽样后为 9,032 张拟合图和 1,842 张验证图，保留完整的 697 张 Eigen 测试图。

用训练侧有效像素的 GT 与预测深度之比拟合两个全局尺度。Median 先求逐图中位数，再取图间中位数。Log bias 先求逐图平均对数比，再取图间平均并求指数。按独立验证侧的逐图平均 AbsRel 选型，冻结训练侧估计的尺度后才读取测试输入。测试同时报告原始预测和冻结尺度校准后的结果。该实验的对照是公开 ViT-L 原图基线。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src python -u -m explore_b.static.kitti_calibration
```

[配置](../../configs/explore_b/kitti_eigen_calibration.json)固定清单、抽帧步长、权重及输出。运行按 drive 保存结果，重跑复用已完成的 drive。输出中的 `sample_ids.json` 固定采样结果，`selection.json` 记录候选尺度及验证指标，`frozen_scale.json` 固定尺度，`test.json` 汇总测试指标。

本次验证 AbsRel 为原始 0.10160、median 0.08794、log bias 0.08827。选择 median 并冻结尺度 `0.9645402241`。

| 697 张测试图 | AbsRel ↓ | RMSE (m) ↓ | δ1 ↑ |
| --- | ---: | ---: | ---: |
| 同次推理的原始预测 | 0.09829 | 4.08069 | 92.10% |
| Median 校准 | 0.08443 | 3.92320 | 92.60% |

测试 AbsRel 相对下降 14.10%，δ1 上升 0.50 个百分点，δ2 和 δ3 分别下降 0.008 和 0.016 个百分点。三组样本均已全部评分，完整运行约 27 分钟。输出位于 `outputs/explore_b/kitti_eigen_calibration_vitl14_stride5_20261118/`。
