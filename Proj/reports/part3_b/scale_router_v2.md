# 学习校准方向的逐图与区域路由

完整两轮矩阵、KITTI 补跑、四类改善／退化转换以及场景深度审计现统一见
[合并审计报告](scale_calibration_scene_audit.md)。统一配置为
[scale_calibration.json](../../configs/explore_b/scale_calibration.json)，
统一派生数据位于 `outputs/explore_b/scale_calibration/`；本页保留本轮训练与冻结证据。

使用已验收的冻结 UniDepthV2 缓存。NYU 沿用官方 MAT 索引和既有 654／141／654 内部划分，报告书店 11 张和去除该子组后的结果。KITTI 维持 9,032／1,842／697 的 stride-5 开发侧和全部 Eigen 测试图。深度范围、裁剪、相机 Z 和逐图等权沿用上一轮。 [上一轮实验](adaptive_scale.md)

## 方法与控制

- 两个数据集各取旧拟合侧的 Raw、median、weighted median 和上调倍率作为四个候选。Bi 仅使用 Raw 和 weighted median。统计线性探针先于 CNN，按验证 AbsRel 选岭回归超参数。CNN 对每种候选预测相对 Raw 的原尺寸、裁剪后逐图 AbsRel 差值。新的硬路由默认选择预测代价最低的候选。margin 消融在验证集扫描 0、0.001、0.003、0.005；默认动作取该模型支持的候选中验证 AbsRel 最低者。只有超过 margin 才切换。
- 同候选的 Soft Multi 和 Soft U-Net 使用原损失。监督倍率回归拟合加权中位数 log 倍率并限制在候选范围内。局部监督 U-Net 在原损失上增加裁剪区 4×4 候选代价差项；采用 cell 中心双线性取样，少于 32 个 GT 点的 cell 对辅助项权重为零。保留整图平均倍率、NYU 边界 F1 和 KITTI 有效相邻点的对数深度梯度误差。
- 沿用种子 2026／42／114、批量 16、AdamW、学习率 0.0003、最多 30 epochs 和 6 epochs 耐心。候选标签使用全部有效像素，软混合损失复用每图最多 4,096 个训练点。各头联合读取批次，单独选择验证 AbsRel 最低的 checkpoint。
- 同强度固定倍率取验证集的预测平均倍率。验证最优固定倍率在 101 点线性网格以及原 Direct 和候选倍率上选择。对每个逐图倍率预测，做 20 次固定种子的图间打乱，保持倍率分布。只有当前方法族的种子平均对两种对照的验证成组配对 95% 区间上界均小于零时，才判定轻量特征提供了可检出的逐图分配信号。若无任何轻量方法达标，仅补跑池化冻结深度特征的线性代价头。
- 验证选择、margin、固定倍率和条件特征头统一写入冻结记录之后才读取测试缓存内容。测试记录逐图候选 AbsRel、实际分支、上调召回、oracle 差距、相对 Raw 退化率及 P95。Spatial 与同图均值、逐图路由与打乱对照均按场景或 drive 做成组配对 bootstrap。两套测试此前已用于诊断，本轮报告将其作为固定复评集。

方法参考 [Regression with Multi-Expert Deferral](https://proceedings.mlr.press/v235/mao24d.html)、[Adaptive Scaling](https://tae-h-yang.github.io/projects/mde-adaptive-scaling/) 与 [VI-Depth](https://arxiv.org/html/2303.12134)。

## 复现

```bash
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src
python -u -m explore_b.static.calibration --stage run --dataset nyu
python -u -m explore_b.static.calibration --stage run --dataset kitti
```

[配置](../../configs/explore_b/scale_calibration.json)指定上游缓存和统一输出。`frozen.json` 的 router 条目固定 checkpoint、候选与验证策略，`models/router/training.pt` 保存续跑状态；评价输出逐图结果、`test.json` 与倍率图。训练可从最近保存的 epoch 续跑，冻结特征按图缓存，全部方法共用同一缓存。

## 冻结测试结果

下表的网络设置报告三个独立种子的均值。统计探针与冻结特征头各有一个由验证选出的拟合。退化按逐图 AbsRel 严格大于同次 Raw 定义。

| 设置 | NYU AbsRel ↓ | NYU 退化率 ↓ | KITTI AbsRel ↓ | KITTI 退化率 ↓ |
| --- | ---: | ---: | ---: | ---: |
| Raw | 0.129425 | 0% | 0.098289 | 0% |
| 验证最优固定倍率 | 0.102054 | 33.18% | 0.084049 | 27.69% |
| 统计特征 Multi | 0.100551 | 25.08% | 0.083818 | 26.26% |
| 代价 CNN Multi | 0.103246 | 29.51% | 0.084050 | 27.45% |
| Soft Multi，同候选旧损失 | 0.104373 | 28.19% | 0.084050 | 25.49% |
| 监督倍率回归 | 0.106244 | 26.81% | 0.084097 | 22.91% |
| Soft U-Net，同候选旧损失 | 0.104067 | 26.25% | 0.082492 | 20.80% |
| 局部代价 U-Net | 0.104106 | 27.22% | 0.082632 | 21.23% |
| 冻结特征 Bi | 0.097273 | 18.35% | 0.083850 | 21.95% |
| 冻结特征 Multi | 0.094639 | 19.72% | 0.083047 | 22.09% |
| 冻结特征 Multi + 验证 margin | 0.094444 | 19.88% | 0.083047 | 22.09% |

**NYU 的冻结特征提供了逐图分配信号。** Multi 对比验证最优固定倍率降低 0.00742 AbsRel，场景配对 95% 区间为 [−0.01038, −0.00458]。同强度固定倍率为 0.103148，打乱后均值为 0.109716，两者对应的配对区间均在零以下。Multi 对 102 张 oracle 上调图命中 37 张，共选择上调 50 张；原 CNN 的三个种子都把全部 654 张分给普通 median。剔除书店 11 张后，冻结特征 Multi 仍为 0.093166，固定倍率为 0.100766。#0508 的原始、固定倍率、冻结特征 Multi 误差为 0.11775、0.18315、0.16817，仍是失败案例。

**KITTI 的空间尺度和补跑的冻结特征路由均有分配收益。** 首次实验中统计特征 Multi 在验证集通过了同强度倍率和打乱两项对照，因此没有触发冻结特征补跑；随后按用户要求独立补跑，结果已补入上表。统计特征 Multi 测试集上相对验证最优固定倍率的逐 drive 区间为 [−0.00100, 0.00066]；冻结特征 Multi 通过同强度及打乱对照，但相对验证最优固定倍率的区间仍略跨零，详见补跑小节。空间 U-Net 在两个损失版本上都低于固定倍率。局部代价 U-Net 对自己的同图均值对照，三个种子的 AbsRel 配对区间均在零以下，但两套数据上新增局部监督的平均 AbsRel 都略高于同候选 Soft U-Net。NYU 的边界 F1 只小幅改善，KITTI 相邻稀疏点的对数梯度误差与同图均值对照接近。

验证四分支硬 oracle 的 AbsRel 为 NYU 0.085844、KITTI 0.082276，测试为 0.083037 和 0.079150。它利用 GT 选择候选，表明仍有可缩小的选择误差。所有门控、固定、同强度和空间对照的逐图结果以及 20 次打乱统计见输出目录。两套测试分别核实 654／697 个完整 ID、各 18 个冻结 checkpoint 及其验证最低点、冻结哈希和测试产物写入顺序。 [NYU 结果](../../outputs/explore_b/scale_calibration/nyu/test.json) · [KITTI 结果](../../outputs/explore_b/scale_calibration/kitti/test.json)

## KITTI 冻结特征结果（已并入主流程）

Bi、Multi 和 Multi + margin 已纳入统一配置、执行入口和结果；不再有单独补跑脚本或结果目录。
统一数据位于 `outputs/explore_b/scale_calibration/kitti/`，方法名为 `router/latent_bi`、
`router/latent_multi`、`router/latent_multi_margin`，配置为 `configs/explore_b/scale_calibration.json`。
两组数据的冻结特征头均属于主训练流程，读取自己的 train/dev 选型后冻结，再评价 test。

```bash
python -u -m explore_b.static.calibration --stage train --dataset kitti
python -u -m explore_b.static.calibration --stage eval --dataset kitti
```

现有完整结果会验证后直接复用；显式 `--recompute` 才重新推理。验证 AbsRel：固定倍率
0.08708838、Bi 0.08531747、Multi 0.08479067，Multi 的验证 margin 为 0。
迁移保留 697 张、28 个 drive 的逐图结果、动作和区间，权重与预测值没有改变。

| KITTI 设置 | AbsRel ↓ | δ1 ↑ | RMSE (m) ↓ | 退化率 ↓ | 相对固定倍率救回／新增退化 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 验证最优固定倍率 | 0.084049 | 92.680% | 3.898075 | 27.69% | — |
| 冻结特征 Bi | 0.083850 | 92.721% | 3.898904 | 21.95% | 40／0 |
| 冻结特征 Multi | 0.083047 | 92.713% | 3.899775 | 22.09% | 40／1 |
| 冻结特征 Multi + margin | 0.083047 | 92.713% | 3.899775 | 22.09% | 40／1 |

这里的 Bi 采用零 margin 硬路由，与 NYU 的 Bi 主表定义一致；验证还计算了 Bi 的 margin=0.001，但本轮请求的第三项仅是 Multi + margin。Multi 的 margin=0，两个版本的完整逐图记录完全相同。

| 方法 | 相对验证最优固定倍率的 AbsRel 差值 95% 区间 | 相对同强度倍率 | 相对 20 次打乱 |
| --- | --- | --- | --- |
| 冻结特征 Bi | [−0.001411, +0.000923] | [−0.001469, +0.000782] | [−0.002788, −0.000838] |
| 冻结特征 Multi | [−0.002162, +0.000094] | [−0.002113, −0.000459] | [−0.002832, −0.001365] |

Multi 自身 AbsRel 为 0.083047，同强度固定倍率为 0.084313，打乱均值为 0.085107。因此补跑支持冻结特征提供逐图分配信号，但相对验证最优固定倍率的区间仍略跨零，不能宣称已明确超过该固定方法。RMSE 也未优于固定倍率。Soft U-Net 的平均 AbsRel 仍较低，暂不据此选择最终方法。

测试硬 oracle 上调图为 47 张，Multi 只选上调 2 张，其中命中 1 张，召回 2.13%，精度 50%；主要收益来自 Raw／普通 median／weighted median 的选择，上调能力仍弱。新增退化为 `2011_09_26_drive_0086_sync:image_02:0000000655`，Raw／固定／Multi AbsRel 为 0.231723／0.174058／0.246690；实际误选了上调。这是原统计路由也出现过的失败图，并未被更丰富冻结特征解决。

[统一测试结果](../../outputs/explore_b/scale_calibration/kitti/test.json) · [逐图动作](../../outputs/explore_b/scale_calibration/kitti/test_actions.json) · [逐图指标](../../outputs/explore_b/scale_calibration/kitti/test_per_image.json) · [迁移复核收据](../../outputs/explore_b/scale_calibration/migration_receipt.json)

## 两个数据集的完整三指标比较

网络设置为三个种子的指标均值，非 ensemble；统计特征及冻结特征头为各自由验证选出的单次岭回归拟合。固定倍率由各自验证集选择。NYU 654 张、KITTI 697 张；δ1 越高越好，AbsRel、RMSE 越低越好，RMSE 单位为米。

| 类别 | 方法 | NYU AbsRel ↓ | NYU δ1 ↑ | NYU RMSE ↓ | KITTI AbsRel ↓ | KITTI δ1 ↑ | KITTI RMSE ↓ |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 原始 | Raw | 0.129425 | 87.565% | 0.423729 | 0.098289 | 92.102% | 4.080687 |
| 固定 | 验证最优固定倍率 | 0.102054 | 89.714% | 0.393166 | 0.084049 | 92.680% | 3.898075 |
| 逐图 | 统计特征 Multi | 0.100551 | 90.824% | 0.382359 | 0.083818 | 92.639% | 3.900947 |
| 逐图 | 代价 CNN Multi | 0.103246 | 90.088% | 0.387809 | 0.084050 | 92.671% | 3.898578 |
| 逐图 | Soft Multi | 0.104373 | 90.195% | 0.387032 | 0.084050 | 92.653% | 3.908831 |
| 逐图 | 监督倍率回归 | 0.106244 | 90.185% | 0.387576 | 0.084097 | 92.616% | 3.918339 |
| 逐图 | 冻结特征 Bi | 0.097273 | 91.911% | 0.372565 | 0.083850 | 92.721% | 3.898904 |
| 逐图 | 冻结特征 Multi | 0.094639 | 92.269% | 0.364335 | 0.083047 | 92.713% | 3.899775 |
| 逐图 | 冻结特征 Multi + margin | 0.094444 | 92.273% | 0.364384 | 0.083047 | 92.713% | 3.899775 |
| 空间 | Soft U-Net | 0.104067 | 90.552% | 0.382505 | 0.082492 | 92.693% | 3.894149 |
| 空间 | 局部监督 U-Net | 0.104106 | 90.445% | 0.384333 | 0.082632 | 92.728% | 3.893369 |
