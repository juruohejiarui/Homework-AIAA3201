# 单图校准种子 Ensemble

NYU MAT 654 张与 KITTI Eigen 697 张 held-out 图全部评估。每组以种子 `2026 / 42 / 114` 的冻结预测等权逐像素平均，再按既有协议裁剪和评分。共享同一前端深度的三个成员可等价地平均倍率。U-Net 先将每个成员的倍率图恢复至原图画布，再做平均。

每个数据集包含 12 个训练模型族、2 个带验证 margin 的路由和 3 个空间倍率取均值的对照。Raw、Direct、统计特征岭回归、冻结特征岭回归及其 margin 只有一次拟合或无需拟合，保留在原对照表中。

## Held-out 结果

Δ 为 Ensemble AbsRel 减去三个单种子 AbsRel 的均值，负值表示 Ensemble 改善。RMSE 单位为米。

| 设置 | NYU AbsRel | NYU δ1 | NYU RMSE | NYU Δ | KITTI AbsRel | KITTI δ1 | KITTI RMSE | KITTI Δ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `adaptive/bi_gate` | 0.104700 | 90.158% | 0.387519 | -0.000001 | 0.084452 | 92.599% | 3.924024 | -0.000021 |
| `adaptive/multi_gate` | 0.104451 | 90.180% | 0.387232 | -0.000005 | 0.084461 | 92.599% | 3.924569 | -0.000031 |
| `adaptive/multi_gate_no_penalty` | 0.103282 | 90.096% | 0.387686 | -0.000003 | 0.084469 | 92.601% | 3.923456 | -0.000000 |
| `adaptive/multi_gate_no_uncertainty` | 0.104613 | 90.163% | 0.387436 | -0.000001 | 0.084478 | 92.600% | 3.923848 | -0.000005 |
| `adaptive/scale_regression` | 0.104873 | 90.192% | 0.387285 | -0.000027 | 0.084485 | 92.595% | 3.924029 | -0.000011 |
| `adaptive/unet_gate` | 0.104873 | 90.389% | 0.383981 | -0.000303 | 0.083951 | 92.635% | 3.921073 | -0.000182 |
| `adaptive/unet_mean` | 0.105583 | 90.289% | 0.386025 | -0.000085 | 0.084805 | 92.603% | 3.932396 | -0.000043 |
| `router/risk_bi` | 0.102044 | 89.784% | 0.391967 | -0.000000 | 0.084041 | 92.680% | 3.898134 | -0.000007 |
| `router/risk_bi_margin` | 0.102044 | 89.784% | 0.391967 | -0.000000 | 0.084041 | 92.680% | 3.898134 | -0.000007 |
| `router/risk_multi` | 0.103246 | 90.088% | 0.387809 | +0.000000 | 0.084030 | 92.671% | 3.898481 | -0.000020 |
| `router/risk_multi_margin` | 0.102044 | 89.784% | 0.391967 | -0.000000 | 0.084007 | 92.681% | 3.898108 | -0.000022 |
| `router/scale_target` | 0.106215 | 90.191% | 0.387507 | -0.000029 | 0.084063 | 92.617% | 3.918162 | -0.000033 |
| `router/soft_multi` | 0.104368 | 90.197% | 0.387021 | -0.000006 | 0.083937 | 92.658% | 3.908202 | -0.000113 |
| `router/unet_local` | 0.103903 | 90.469% | 0.383467 | -0.000203 | 0.082236 | 92.733% | 3.892377 | -0.000396 |
| `router/unet_local_image_mean` | 0.104558 | 90.345% | 0.385283 | -0.000044 | 0.083699 | 92.698% | 3.911219 | -0.000111 |
| `router/unet_soft` | 0.103675 | 90.613% | 0.381260 | -0.000392 | 0.082283 | 92.695% | 3.893692 | -0.000210 |
| `router/unet_soft_image_mean` | 0.104657 | 90.463% | 0.383738 | -0.000135 | 0.083838 | 92.668% | 3.913749 | -0.000044 |

## 结果文件

逐图记录、成员及哈希、退化率、相对 Raw／固定倍率的救回或新增退化，以及相对种子均值的场景／drive 配对区间均在各输出目录内。新评测使用缓存的逐图倍率和空间图，无需重新训练或运行 UniDepthV2。

- [NYU 结果](../../outputs/explore_b/scale_calibration_ensemble/nyu/test.json) · [逐图](../../outputs/explore_b/scale_calibration_ensemble/nyu/test_per_image.json)
- [KITTI 结果](../../outputs/explore_b/scale_calibration_ensemble/kitti/test.json) · [逐图](../../outputs/explore_b/scale_calibration_ensemble/kitti/test_per_image.json)

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src python -u -m explore_b.static.calibration_ensemble
```
