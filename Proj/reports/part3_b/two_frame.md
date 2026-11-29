# Part 3 两帧校准与融合

截至 2026-11-29，最新完成的是 NYU seed 2026 的 4 epoch 训练及完整 Dev/Test，
全部指标、房间配对区间和输出消融见[融合总汇](retrospective_20261129/04_fusion_and_ablations.md)。
NYU 其他种子及 TUM 融合尚未完成，下面的数据规模和缓存覆盖不是训练完成数量。

## 数据和划分

| 数据 | 训练 | 开发 | 测试 |
| --- | --- | --- | --- |
| NYU H5 | 196 个物理房间，38,503 帧对 | 49 个物理房间，8,801 帧对 | 官方测试房间协议，42,024 帧对 |
| TUM RGB-D | 38 段普通录制，59,643 帧对 | 9 段普通录制，17,967 帧对 | 33 段官方 validation，46,949 帧对 |

NYU 按物理房间隔离，TUM 按完整录制隔离。同一录制的相邻保留帧组成输入。NYU 视频校准使用独立的 H5 训练帧，TUM 使用自己的普通录制训练帧。两者各在开发侧选择 gate 候选倍率和 checkpoint。NYU 的 654 张 MAT 测试图继续用于独立单图实验。

新 NYU 视频测试 H5 保留真实时间戳，通过深度时间戳匹配 RGB，执行去畸变、投影到 RGB、cross-bilateral 填洞和每五个深度帧取一帧。三段官方训练录制提供了 94 张对应 H5 图，核验 RGB 94/94、深度 91/94 逐像素一致。

## 模型与评测

用冻结 UniDepthV2 ViT-S/14 独立估计当前帧、前帧米制深度，各数据集使用自己的冻结尺度。以 Farneback 光流把前帧变换到当前坐标，用前后向一致性和有效区域输入 Guided 置信度融合头。历史无效时输出当前帧的校准深度。训练只用训练帧对，开发侧选 checkpoint，测试分别报告原始、仅校准、校准加融合三组的米制误差、时序一致性和耗时。

[活动配置](../../configs/explore_b/unidepthv2_fusion_protocol.json)与固定场景清单 `storage/part3_b/video_split_v2.json` 对应。正式配对位于 `outputs/part3_b_video_v2/data.json`。正式 NYU H5 与 TUM 配对通过场景隔离审计和文件核验。启动、测速和调配指令见[两帧训练启动与调配](video_training.md)。

## NYU 测试数据准备

在仓库根目录的项目 Conda 环境下运行。先查看离线下载计划，随后可用相同四路 Range 命令开始或续跑。

```bash
python Proj/maintenance/prepare_nyu_h5_test.py --plan
python Proj/maintenance/prepare_nyu_h5_test.py --range-workers 4
python Proj/maintenance/audit_metric_video_split.py
```

H5 输出位于 `~/Documents/Resources/Datasets/nyu_depth_v2/h5/test_video/`。下载、解压与预处理按录制流水执行，复用既有断点和回执。每段通过成品校验后才清理脚本生成的原图与深度。坏帧记录在回执中，完整测试数据就绪后由脚本更新正式 manifest。

## 两帧组件缓存

正式 NYU/TUM 两帧清单的目标覆盖是 218,700 张独立输入图和 213,887 对双向光流。缓存位于
`/media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video/`。
UniDepthV2 ViT-S/14 对每张原始 RGB 独立推理，写入 384×512 画布上的 FP32 米制深度。
Farneback 使用同一画布，每对保存前向和反向光流。旧光流逐对核验来源与数值，
两个方向均与当前实现相差不超过 0.002 像素时复用旧文件。
NPZ 使用无损 DEFLATE 9。已有低等级压缩成品在校验后原地原子重压缩，保留 FP32 数组与缓存身份。
读取侧使用 `VideoCache.pair_data(row, scale)`，把按样本返回的张量合批后交给
`pair_geometry`。每个划分使用所属数据集冻结的尺度。

在项目根目录运行。每条命令启动一个可分离的 screen 会话。

```bash
bash Proj/maintenance/video_cache_screen.sh depth --dataset nyuv2 \
  --report Proj/outputs/part3_b_video_v2/cache_audit/depth-nyuv2-build.json
bash Proj/maintenance/video_cache_screen.sh depth --dataset tum --ssh-depth Dgx-e \
  --report Proj/outputs/part3_b_video_v2/cache_audit/depth-tum-build.json
bash Proj/maintenance/video_cache_screen.sh flow \
  --report Proj/outputs/part3_b_video_v2/cache_audit/flow-build.json
```

用 `screen -ls` 查看会话，`screen -r <会话名>` 进入。Ctrl+C 停止生成，
终端退出会话后重跑对应命令即可接着做。Ctrl+A 然后按 D 可分离会话并保持运行。
Dgx-e 通过该会话中的 SSH 工作者接收 TUM RGB，返回单帧深度，缓存文件由本机提交。
`audit-all` 会话等待全部构建回执后进行全量读取审计。
旧目录的 `migration-plan` 只扫描源文件并生成清单。
`migration-finish` 等待清单，迁移并核验保留项后按清单退役原目录。
日志、清单和审计报告位于 `Proj/outputs/part3_b_video_v2/cache_audit/`。
