# 复现资料

- [统一成果 Release](https://github.com/juruohejiarui/Homework-AIAA3201/releases/tag/project3-submission-20261211)包含非缓存成果、中间结果、两套冻结融合权重、Gate 与前端 checkpoint、逐样本分数、训练曲线和过山车深度。下载全部分卷后运行 `sha256sum -c SHA256SUMS`，再用 `cat outputs-no-cache.tar.gz.part-* | tar -xz -C /path/to/repository` 恢复项目。原始数据集需另行准备。
- [证据目录](evidence/)保留聚合表和逐帧诊断。对评测归档解包后，可用再统计脚本从批次评分重建配对区间。项目正式评测命令以 `Proj` 为工作目录，用 `PYTHONPATH=src python -m explore_b.video.run evaluate --dataset nyuv2 --seed 2026 --batch-size 8 --resume`，另一个数据集改为 `tum`。本机默认操作显式加入 `--cache-root /media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video`。仅复核统计时直接使用保存评分，无需 RGB-D 数据盘或 GPU。
- 从仓库根目录运行 `python Proj/reports/part3_b/video_results_20261207/evidence/compare_fusion_20261207.py` 重建全量配对统计。运行同目录的 `recompute_temporal_ci.py` 可按房间或录制重算 Raw、U、R 和规则融合的时序区间。
- 过山车推理与评分脚本为 `evidence/clip_infer.py`、`evidence/clip_score.py`。在 `Proj` 下使用 `PYTHONPATH=src` 调用。输入为统一 Release 中 `outputs/baselines/rollercoaster_20261119` 下的 RGB、光流和掩码。冻结推理使用 CUDA，评分只需 CPU。脚本将新输出写在 `outputs/explore_b/clip_20261207`。也可直接解压本期 `clip-depth.tar` 查看浮点预测。
- 补充的有符号偏差统计使用冻结预测缓存与原 GT。以 `Proj` 为工作目录运行 `PYTHONPATH=src python reports/part3_b/video_results_20261207/evidence/audit_signed_scale.py --cache-root /media/hjr/Data/Resources/cache/Homework-AIAA3201/explore_b/video --output /tmp/signed_scale.json`。脚本读取 MAT 静态缓存以及视频原 GT 和数据盘深度缓存，只计算统计，无需 GPU。
