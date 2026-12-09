# Explore B 实验总览

更新于 2026-12-07。冻结 UniDepthV2 ViT-S/14，以单图尺度校准、逐图与空间 gate、两帧融合分别改进米制精度和视频稳定性。静态与视频实验各有独立的数据和 GT 协议。

| 研究问题 | 实验与证据 |
|---|---|
| 数据集、GT、切分与泄漏 | [静态及视频数据协议](../retrospective_20261129/01_protocols_and_splits.md)，[视频切分审计图](../video_split_audit_assets/) |
| 单图方法与完整结果 | [单图校准分析](../retrospective_20261129/02_static_calibration.md)，[NYU 103 项、KITTI 101 项完整矩阵](../retrospective_20261129/06_full_static_matrix.md) |
| 单图消融和逐场景抽查 | [场景深度、四类转换及消融](../scale_calibration_scene_audit.md)，[NYU 透明、反光和高误差样本](../nyu_failure_audit.md) |
| 视频固定倍率、gate 与诊断 | [低容量 gate、三种子、历史双基线](../retrospective_20261129/03_video_calibration_and_risk.md)，[TUM 两种固定倍率与 34 帧抽样](../tum_global_calibration_analysis.md) |
| 当前方法解释和跨数据集推断 | [尺度、gate 和融合的作用](method_analysis.md) |
| 当前融合全表及消融 | [NYU 与 TUM 的 Dev、Held-out 及完整输出消融](fusion_tables.md)，[完整配对统计和训练曲线数值](evidence/comparison.html) |
| 域内时序统计和指定片定性实验 | [视频稳定性及抽样分析](temporal_analysis.md)，[同步对比视频](media/compare.mp4) |
| 复现及资产 | [本轮复现文件与冻结权重](reproduce.md)，[历史实施及发布恢复](../retrospective_20261129/05_implementation_and_release.md) |

## 主要结果

- 静态固定校准使 NYU MAT 和 KITTI Eigen 的 AbsRel 分别降低 21.2% 和 14.5%。NYU 冻结特征 gate 在匹配固定强度和倍率打乱消融下仍有收益。
- 视频固定倍率使 NYU H5 的 AbsRel 降低 22.4%。TUM 的训练锚点在测试 22/33 段录制上退化，Mean Gate 可部分纠正过度下调，仍有 δ1 损失。
- 有符号偏差审计显示，Raw 在 NYU MAT 和 H5 上分别偏远约 6.8% 和 8.8%，固定 Log bias 倍率后均接近零。TUM 测试抽样的平均偏差区间跨零，三个固定倍率的全量测试 ΔAbsRel 区间也均跨零。[偏差与校准收益分析](method_analysis.md#有方向的-raw-偏差与校准收益)
- 预先按 Dev AbsRel 选出的 NYU Weighted median + R 和 TUM Mean + R，在各自测试集将 AbsRel 从 0.153440 降至 0.110696、从 0.242722 降至 0.199672。所有 24 个头均改善各自父基线的 AbsRel 和 RMSE，逐帧仍可能退化。
- 不带校准的 Raw + U/R 在 TUM 显著降低 GT 补偿时序误差，在 NYU 的配对区间跨零。Dev 消融显示历史混合压低时序误差，逐帧深度修正贡献主要深度精度。
- 在课程指定的单段跨域片中，NYU-R 的光流对齐帧对均值降低 20.3%，NYU-U 的三帧变化 P95 降低 28.1%。TUM 权重在这段素材上的平均稳定性未改善。

历史报告固定到 2026-11-29，用于追踪静态、旧 gate 和已归档实验。当前融合完成了两个数据集各一个种子和各 12 个头。所有现行结果均为四个 epoch 权重。融合仍缺跨种子复测和独立训练的等容量单帧 U-Net 对照。
