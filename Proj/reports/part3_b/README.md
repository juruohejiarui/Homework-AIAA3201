# 方向 B 实验结果

- [截至 2026-11-29 的完整成果与讨论总汇](retrospective_20261129/README.md)：五份专题报告、全量静态矩阵与总览，覆盖协议、两轮单图校准、视频 gate、失败机制、TUM 风险和最新融合消融。
- [最新 NYU H5 融合 Dev 与 Test](retrospective_20261129/04_fusion_and_ablations.md)：seed 2026、4 epochs、12 个头；区分完整 Dev、正式测试和仅在 Dev 完成的输出分解。其他融合种子及 TUM 融合尚未完成。
- [运行与非缓存 Release 恢复说明](retrospective_20261129/05_implementation_and_release.md)：Data 盘缓存路径、共享计算、分卷恢复和缓存排除边界。
- [TUM 两种固定全局校准的失效分析](tum_global_calibration_analysis.md)：固定锚点与重新拟合、33 段录制、34 帧抽样、倍率曲线和后续 gate 设计启示。

- [完整尺度校准矩阵与场景深度审计](scale_calibration_scene_audit.md)：两轮实验和 KITTI 补跑的统一入口；含全部种子／消融、四类转换、深度分层和分层抽样图。
- [NYU 透明／镜面与特殊失败案例](nyu_failure_audit.md)：原始传感器与补洞 GT、58 张分层样本、回退／严格救回、持续／新增退化和原始高误差。
- [第二轮：校准方向与尺度路由](scale_router_v2.md)：逐图路由、冻结特征及空间倍率。
- [第一轮：自适应尺度校准](adaptive_scale.md)：Direct、gate 和原始消融。
- [单图校准](single_image.md)
- [两帧融合](two_frame.md)

静态完整矩阵的唯一配置：`Proj/configs/explore_b/scale_calibration.json`。
静态完整矩阵的唯一数据目录：`Proj/outputs/explore_b/scale_calibration/`。
视频主线另使用 `unidepthv2_fusion_protocol.json`、`video_training.json` 及
`video_calibration_low_capacity/`、`video_fusion/`，不与 MAT 静态协议混合。
每个数据集的 `frozen.json` 固定全部模型；`manifest.json` 记录迁移来源，原目录不再保留。

从仓库根目录重新生成合并数据和审计：

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src \
  /home/hjr/miniconda3/envs/aiaa3201/bin/python -m explore_b.static.calibration --stage audit
```

`--stage verify` 验证所有结果；`--stage train` 训练／续跑，`--stage eval` 评价，
`--stage run` 顺序执行训练和评价。可用 `--dataset nyu` 或 `--dataset kitti` 指定训练／评价范围。
现有冻结结果验证后直接复用，显式 `--recompute` 才重算已有测试。旧执行脚本与旧实验配置已移除。
报告中所有统计均可从统一逐图数据重建。
