# 米制深度实验 TODO

## 单图校准

- [x] 保留 NYU MAT 795 张开发图和 654 张独立测试图的校准结果。冻结 ViT-S/14，RGB-only，FP32。
- [x] 固定 KITTI Eigen 单图样本，测试 697 张，拟合和开发 drive 与测试 drive 完全隔离。固定相机 Z GT、Garg crop 和 0.001–80 m 范围。
- [ ] 成功复现 UniDepthV2 论文表 VI 的 KITTI Eigen 微调基线。固定权重、输入设置和测试评分。
- [x] 用公开 ViT-L 做独立尺度校准。训练和开发侧按 drive、相机每 5 帧保留 1 帧，用 9,032 张拟合、1,842 张开发图选型并冻结 median 尺度，完整 697 张测试图的 AbsRel 从 0.09829 降至 0.08443。

## NYU H5 和 TUM 两帧融合

- [x] 正式视频 manifest 仅保留 NYU H5 和 TUM。按物理房间及录制隔离。NYU H5 632 张独立校准池与 NYU MAT 静态校准结果分别记录。TUM 33 段官方 validation 用于测试。
- [ ] 完成 NYU 原始测试侧流式下载和 H5 转换，续跑使用 `python Proj/maintenance/prepare_nyu_h5_test.py --range-workers 4`。成品纳入视频 manifest 后验证 215 场景范围及坏帧跳过记录。
- [ ] 冻结 NYU 632 张训练侧校准尺度，以 TUM 普通录制训练侧独立拟合 TUM 尺度，开发侧只做选择。GT 仅用于拟合、训练或评分各自阶段。测试 GT 不参与选型。
- [ ] 使用独立前帧和当前帧。接入已迁移的 Farneback、warp、前后向一致性和 Guided 置信度网络；无有效历史时回退当前校准预测。对两个帧的米制预测重新生成组件缓存，记录模型、源图、分辨率、精度和坐标。Farneback 可按已核验配对与画布复用。
- [ ] 训练两帧融合头，记录独立 checkpoint、采样、预算、验证选型和重启身份。评估原始、仅校准和校准加融合三组，报告米制误差、时序指标、耗时和失败样例。诊断相对指标与米制主指标分开。

当前配置和入口见 [Proj README](../Proj/README.md)。
