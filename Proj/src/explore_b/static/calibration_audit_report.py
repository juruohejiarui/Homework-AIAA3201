"""Readable report for the versioned, consolidated calibration audit."""
import shutil

import numpy as np

from depth_project.paths import PROJECT
from depth_project.io import read_json, write_json


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |', '| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(map(str, row))+' |' for row in rows])+'\n\n'


def write_report(cfg, merged, metadata, aggregates, samples, development):
    output = PROJECT/cfg['output']
    dst = PROJECT/'reports/part3_b'
    assets = dst/'scale_calibration_assets'
    assets.mkdir(parents=True, exist_ok=True)
    copied = ['matrix.csv', 'sample_cases.json', 'depth_quartiles.png', 'bias_depth_scatter.png',
              'kitti_scene_inventory.png', 'manifest.json', 'config.json']
    copied.extend(f'{ds}_{name}_samples.png' for ds in ('nyu', 'kitti')
                  for name in ('latent_multi', 'unet_soft_2026'))
    for name in copied:
        shutil.copy2(output/name, assets/name)
    write_json(assets/'scene_summary.json', [r for r in aggregates if r['method'] in
               ('router/latent_multi', 'router/unet_soft_2026', 'router/fixed_best') and
               r['kind'] != 'physical_group'])
    write_json(assets/'development_sample_metadata.json', development)
    doc='''# 完整尺度校准矩阵：转换、场景与深度审计

日期：2026-11-19。覆盖 NYU MAT 654 张、KITTI Eigen 697 张；本轮只复用已有预测、倍率图和冻结结果，无新增训练或模型选择。

2026-11-20 补充：[NYU 透明／镜面与特殊失败案例审计](nyu_failure_audit.md)，核对原始传感器／补洞 GT，并细分救回、持续退化、新增退化及原始高误差案例。

## 1. 合并内容和统一入口

唯一配置为 [scale_calibration.json](../../configs/explore_b/scale_calibration.json)，
同时定义训练、前端、两个模型族、冻结特征头、评价及审计。唯一执行入口为 `explore_b.static.calibration`。
实际数据统一位于 `outputs/explore_b/scale_calibration/`：两组各自共用一份 cache 与 latent，
权重和优化器状态位于 `models/adaptive` 与 `models/router`，逐图倍率图合为每张图一个 NPZ。
KITTI 的冻结特征头已经并入 router 主流程，独立补跑代码和目录已移除。

三个旧结果根目录及旧汇总目录、三份旧配置与专用执行脚本均已替换，重新训练、评价和审计不依赖它们。
每组 `frozen.json` 固定两类 checkpoint、统计/冻结特征头、margin、倍率和缓存身份；
根目录 `config.json` 保存当前配置快照，`manifest.json` 仅保留迁移前的生成身份与哈希作为来源记录，
不再读取历史路径。`adaptive/` 与 `router/` 是统一结果中的方法名称空间，用于区分真实不同的架构／候选／损失。

本次迁移逐项核对了 353,558 条原逐图记录、原汇总字段、72 个 checkpoint 哈希和全部原倍率图；
迁移后的 72 个模型头均通过 CPU 推理核查，两组完整 latent 测试动作可重建。
[迁移复核收据](../../outputs/explore_b/scale_calibration/migration_receipt.json)记录检查结果。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src \
/home/hjr/miniconda3/envs/aiaa3201/bin/python -m explore_b.static.calibration --stage audit
```

`--stage verify` 只验证配置、权重、数据划分和结果；`--stage train` 训练／续跑完整矩阵，
`--stage eval` 评价冻结模型，`--recompute` 才会重算已有测试结果。审计命令只复用已迁移结果，不启动训练或推理。
统一目录下每个数据集都有 `test.json`、`test_per_image.json`、`validation.json`、`history.json`、
`assignment.json`、`test_actions.json`、`cohort.json`、`transitions.json` 和 `image_metadata.json`。
分别保存矩阵指标、逐图指标、验证指标、训练历史、打乱对照、带 ID 顺序的逐图动作、完整划分 ID／物理组、四类 ID 和 GT 深度／原预测偏差。
两轮共有 Raw 的逐图三指标、ID、物理组一一核对；补跑重复项及冻结链核对通过。

'''
    doc+=table(['数据集','图数','旧 adaptive 条目','合并 router 条目','总条目'],
               [[ds,len(content['rows']),sum(k.startswith('adaptive/') for k in content['matrix']),
                 sum(k.startswith('router/') for k in content['matrix']),len(content['matrix'])]
                for ds,content in merged.items()])
    doc+='''这些条目包含独立种子、固定基线、margin、同强度和空间均值对照，不能称为这么多个独立训练模型。
[完整矩阵 CSV](scale_calibration_assets/matrix.csv)包括每项的 AbsRel、RMSE、δ1、严格改善／持平／退化数及四类转换。

## 2. 四类转换的定义

统一参照为本轮验证选出的 `router/fixed_best`，Raw 为同次冻结 UniDepthV2 的原预测；
旧轮次也重新对这个统一固定参照分类，因此可能比旧报告相对 weighted median 的计数相差一两张。
NYU 固定倍率为 0.9179947684，KITTI 为 0.9530628575。退化严格定义为逐图 AbsRel > Raw，不用打印后的舍入数判断。

- 救回：固定参照退化，当前方法不退化。
- 新增退化：固定参照不退化，当前方法退化。
- 保持改善／持平：两者均不退化。该列包含回退 Raw、丢失原有收益的情况，不等于“收益保持不变”。
- 保持退化：两者均退化，也可能比固定参照明显减轻了退化。

四类互斥且覆盖全部图；另报严格优于 Raw 与等于 Raw 的数量，避免把回退当作真正修正。

'''
    for ds,content in merged.items():
        doc+=f'### {ds.upper()}：代表设置的转换计数\n\n'
        methods=['router/fixed_best',*cfg['sample_methods']]
        doc+=table(['方法','救回','新增退化','保持改善／持平','保持退化','严格改善','等于 Raw'],
                   [[key,*[content['matrix'][key]['transitions'][s] for s in
                           ('rescued','introduced','kept_improved','kept_harmed')],
                     content['matrix'][key]['improved_count'],content['matrix'][key]['equal_count']]
                    for key in methods])
    doc+='''NYU 的 Bi 救回 97 张，全部是回退 Raw；同时有 40 张原本固定倍率改善的图被退回 Raw。
Multi 的 91 张救回里，47 张严格改善、44 张持平；保持不退化的 434 张中另有 19 张持平。
KITTI Bi 的 40 张救回也全部持平，并有 38 张原有改善被回退；Multi 的 40 张救回为 23 张严格改善、17 张持平。
这解释了 Bi 更保守但未必平均更准；Multi 的更丰富选择带来了收益，也带来 NYU 3 张、KITTI 1 张新增退化。

对 U-Net／CNN 的代表可视化固定使用 seed2026，统计表和附录保留所有种子，不按测试成绩挑选种子。
网络三种子的平均指标不能当作一个 ensemble 的逐图行为；四类计数在独立种子上分别计算。

## 3. 场景类型与总体深度

总体深度使用每张图评分掩码内 GT 的中位数；均值、P10、P90、有效像素数和原预测／GT 中位比均保存在 metadata。
NYU 是指定室内裁剪的稠密 GT；KITTI 是 Garg 区域内单帧 LiDAR 相机 Z 的有效点，排除了天空且采样非均匀，不能解释为整幅 RGB 的可见空间平均深度。
每张图、每组汇总均按图等权，不按 GT 点数加权。

NYU 场景类型由数据场景名去除编号得到。KITTI 没有在本实验里使用官方逐图场景类型标签；
按 28 个 drive 的首／中／末测试 RGB 缩图（共 84 帧）进行人工粗分类，
记录在[统一配置的 scene_labels](../../configs/explore_b/scale_calibration.json)，混合道路有显式 mixed 标签。
这种 drive 级标注只用于粗略描述，不能证明每张图都是同一种道路环境，也不能做像素级物体语义归因。

![KITTI 场景索引](scale_calibration_assets/kitti_scene_inventory.png)

### 深度分层

固定米制分箱之外，按测试图 GT 中位深度分成四等人数分层。分层是描述性审计，不用于调整模型。

'''
    doc+='''对训练和验证侧各以固定种子无放回抽 128 张（每图等概率，不按内容选取），
只读取既有缓存的 GT 和 Raw。下表给出图级 GT 中位深度的分布与基础尺度偏差，
训练／验证为抽样，测试为全量，不能把前者的极值当成完整数据范围。
[抽样 ID 与数值](scale_calibration_assets/development_sample_metadata.json)。

'''
    distribution=[]
    for ds in metadata:
        for split in ('train', 'dev', 'test'):
            records = metadata[ds] if split == 'test' else [r for r in development[ds] if r['split']==split]
            population = len(merged[ds]['cohorts'][split])
            distribution.append([ds,split,f'{len(records)}/{population}',
                 ' / '.join(f'{v:.3f}' for v in np.quantile([r['median_gt_m'] for r in records],[.1,.5,.9])),
                 f'{np.median([r["raw_median_ratio"] for r in records]):.3f}'])
    doc+=table(['数据集','划分','抽样／总体图数','GT 中位深度 P10／P50／P90(m)','Raw/GT 中位比的中位数'], distribution)
    doc+='''抽样中，NYU 训练／验证／测试的 GT 图级中位深度 P50 为 2.78／2.57／2.57 m，
Raw/GT 中位比为 1.054／1.075／1.075；测试并未整体变成更远的场景。
KITTI 对应深度约 11.76／11.66／12.13 m，比例约 1.035／1.044／1.038，深度范围重叠较多。
这组抽样不足以把方法的验证／测试差异归结为简单的总体近远分布漂移；后面的场景及基础偏差切片更具体。

'''
    doc+=table(['数据集','GT 中位深度最小／Q25／Q50／Q75／最大（米）'],
               [[ds,' / '.join(f'{v:.3f}' for v in np.quantile([r['median_gt_m'] for r in info],[0,.25,.5,.75,1]))]
                for ds,info in metadata.items()])
    doc+=table(['数据集','GT 深度分箱','图数','GT 中位数','Multi ΔAbsRel vs Raw','Multi ΔAbsRel vs 固定','U-Net ΔAbsRel vs Raw'],
               [[ds,r['value'],r['n'],f'{r["median_gt_m"]:.2f}',f'{r["delta_raw"]:+.6f}',f'{r["delta_fixed"]:+.6f}',
                 f'{next(v["delta_raw"] for v in aggregates if v["dataset"]==ds and v["method"]=="router/unet_soft_2026" and v["kind"]=="depth_bin" and v["value"]==r["value"]):+.6f}']
                for ds in metadata for r in aggregates if r['dataset']==ds and r['method']=='router/latent_multi' and r['kind']=='depth_bin'])
    doc+='''差值为负代表改善。NYU 小于 2 m 的浅景原预测高估更明显，固定下调本来就很有效；
大于 4 m 的 35 张中固定倍率只平均改善约 0.00166，Multi 改善约 0.03085，但样本少。
按等人数分层，Multi−固定的 AbsRel 差从最浅层的 +0.000883（略差）
变为最深层的 −0.017810（改善）。
KITTI 图像 GT 中位数范围仅 5.19–18.52 m，不能把这一结果外推到“20–80 m 中位深度的远景”。
其最浅与最深四分层 Multi 相对固定的差分别为 +0.000700、−0.002839。

![深度分层](scale_calibration_assets/depth_quartiles.png)

深景的绝对收益不一定更大：KITTI 最深分层本身的 Raw 改善小于浅景，只是固定倍率在深景更容易过校准，
所以自适应相对固定的优势更大。近远深度、场景类型和基础偏差相互关联，本分析没有把它们分离为独立因果效应。

### 原始尺度偏差比“深或浅”更直接

NYU 固定倍率保持改善的 437 张，Raw／GT 中位比的组中位数约 1.111；固定后仍退化的 217 张约 0.976。
KITTI 对应约 1.049 与 1.005。整体下调最适合明显高估的图，接近正确或低估的图更容易受损。
但 median ratio 不能概括整张图的全部像素误差：新增上调失败样例的中位比反而 >1，表明路由的方向判断有误。

![深度与基础偏差](scale_calibration_assets/bias_depth_scatter.png)

'''
    doc+=table(['数据集','Raw/GT 中位比区间','图数','固定退化数','Multi 退化数','U-Net 退化数'],
               [[ds,r['value'],r['n'],r['harmed'],
                 next(z['harmed'] for z in aggregates if z['dataset']==ds and z['method']=='router/latent_multi' and z['kind']=='raw_bias' and z['value']==r['value']),
                 next(z['harmed'] for z in aggregates if z['dataset']==ds and z['method']=='router/unet_soft_2026' and z['kind']=='raw_bias' and z['value']==r['value'])]
                for ds in metadata for r in aggregates if r['dataset']==ds and r['method']=='router/fixed_best' and r['kind']=='raw_bias'])
    for ds in metadata:
        doc+=f'### {ds.upper()} 的场景类型\n\n'
        vals=[r for r in aggregates if r['dataset']==ds and r['method']=='router/latent_multi' and r['kind']=='scene_type']
        vals.sort(key=lambda r:-r['n'])
        doc+=table(['类型','图数','GT 中位数(m)','Multi ΔAbsRel vs Raw','Multi 退化数','U-Net ΔAbsRel vs Raw','U-Net 退化数'],
                   [[r['value'],r['n'],f'{r["median_gt_m"]:.2f}',f'{r["delta_raw"]:+.5f}',r['harmed'],
                     f'{next(v["delta_raw"] for v in aggregates if v["dataset"]==ds and v["method"]=="router/unet_soft_2026" and v["kind"]=="scene_type" and v["value"]==r["value"]):+.5f}',
                     next(v['harmed'] for v in aggregates if v['dataset']==ds and v['method']=='router/unet_soft_2026' and v['kind']=='scene_type' and v['value']==r['value'])] for r in vals])
    doc+='''NYU 的办公室／书房／家庭办公室等组平均改善较大，浴室组改善较小且仍有较多退化；
浴室的镜面、近距离物体与反射在抽样图中可见，但统计没有区分这些因素的贡献。
KITTI 城市商业街、居民区平均收益较大，林荫开放道路收益小且退化比例高。
这些是测试集中同类图的平均关联；少数类（如 foyer、study_room）只有几张，不作普遍排名。

## 4. 分层抽样与目视核对

'''
    doc+=f'生成 {len(samples)} 条方法／图号抽样记录，覆盖 {len({(r["dataset"],r["id"]) for r in samples})} 张独立图。'
    doc+='''每个代表方法、每类转换取“相对固定倍率变化绝对值最大的一张”与“接近该类中位变化的一张”，
第二张优先来自不同物理场景。不存在的类别留空；这不是随机总体样本，不用抽样比例替代全量统计。
逐条包含 RGB、GT、Raw、固定倍率、当前预测及相对 Raw 的误差变化图，
生成时重新计算校准后 AbsRel，必须复现原逐图分数。KITTI 的彩色激光点仅在显示时放大 3 像素，评分不作补洞。
蓝色误差变化表示改善，红色退化，白色不变，饱和范围为 ±0.05；黑色为没有 GT。

[所有抽样图号、深度、类型和指标](scale_calibration_assets/sample_cases.json)。其中 figure 指向统一输出目录的单图。

### 四类情况的具体解释

1. **救回并真正改善：** NYU #0870（厨房，GT 中位深度约 3.21 m）Raw／固定／Multi 为 0.0712／0.1451／0.0357。
   固定下调使整体偏近，Multi 选择上调，使大面积表面误差下降；局部边界仍有坏像素。
   U-Net 的 NYU #1216（客厅，2.63 m）为 0.0418／0.0536／0.0257，体现空间修正能在固定误校准时救回。
2. **新增退化：** NYU #0046 的近距离浴室有镜面／台盆，GT 中位深度仅 1.18 m，Raw/GT 中位比约 1.156；
   固定下调有效，却被 Multi 上调，AbsRel 为 0.1666／0.0927／0.2079。
   #0352 的门厅／楼梯场景深度约 3.32 m 也发生同方向误判；说明新增退化并非只在浅景。
   KITTI drive0086/frame0655 是树木、护栏／近墙占据较多画面的近景，GT 中位深度 5.19 m、Raw/GT 比约 1.224，
   仍被上调，误差从 Raw 0.2317、固定 0.1741 变为 0.2467。
3. **保持不退化但丢失收益：** NYU #0183（卧室，2.01 m）Raw／固定／Multi 为 0.2165／0.1169／0.2165；
   Multi 回退 Raw，因此四类中归入“保持改善／持平”，却放弃了固定原本约 0.0996 的改善。
   KITTI drive0086/frame0223 也有同类回退。这类图必须与严格保持改善分开看。
4. **保持退化但减轻伤害：** 旧 Multi 的 NYU #0508（浴室，2.15 m）0.1178／0.1831／0.1608，
   当前方法比固定好但仍比 Raw 差；U-Net 的 NYU #0015 走廊画面为 0.0993／0.1646／0.1212。
   因此“仍退化”不等于“校准完全无帮助”，“误差图大部分变蓝”也不保证整张图比固定更优。

'''
    for ds in ('nyu', 'kitti'):
        for name in ('latent_multi','unet_soft_2026'):
            doc+=f'![{ds} {name} 抽样](scale_calibration_assets/{ds}_{name}_samples.png)\n\n'
    doc+='''## 5. 整个矩阵的综合判断

- 第一轮图像级 gate 大体表现为温和下调，相比强下调的固定参照降低退化，但未充分利用上调；
  新代价 CNN 在 NYU 退化为单个固定候选，不能把其改善解释为真正的内容路由。
- 冻结特征 Multi 在两组都能通过保持倍率分布的打乱对照，增加了可识别的分配信息；
  NYU 更明显。它仍会对个别高估图错选上调，且失败场景跨浅浴室、较深门厅和室外近墙，不能只靠场景深度设阈值。
- Bi 的安全收益主要来自回退，而非纠正深度；Multi 能真正救回一些低估图，但新增风险必须与平均收益同时保留。
- U-Net 在两个数据集相对同图均值有稳定的空间收益；KITTI 表现更有竞争力。
  新局部监督相对 Soft 原损失的成组区间跨零，没有额外平均收益证据；不能因为救回数变化就宣称消融成功。
- 深景更需要避免统一强下调，但深度只是与原偏差、构图、GT 可见范围共同作用的描述变量。
  场景类平均改善与某个具体图退化可以同时发生；本报告不选择最终方法，也不使用这些测试切片重设倍率／margin。

本轮没有重新将已使用的测试集称为“全新未知测试”。书店 11 张仍属于已知场景敏感性组；
训练／测试规范化场景名有书店重叠。全量矩阵统计和各类抽样都保留它们，既有报告的去书店结果仍可对照。

## 附录：完整矩阵

每个数据集的全部条目都列于下表。R=救回，N=新增退化，K=保持改善／持平，H=保持退化，E=等于 Raw。
对照项、不同种子与两个轮次没有平均成一个模型；相同的数值也不推断为重复训练。

'''
    for ds, content in merged.items():
        doc+=f'### {ds.upper()} 全部 {len(content["matrix"])} 项\n\n'
        doc+=table(['方法','AbsRel','δ1','RMSE(m)','R','N','K','H','E'],
            [[name,f'{z["abs_rel"]:.6f}',f'{100*z["d1"]:.3f}%',f'{z["rmse"]:.6f}',
              *[z['transitions'][s] for s in ('rescued','introduced','kept_improved','kept_harmed')],z['equal_count']]
             for name,z in content['matrix'].items()])
    path=dst/'scale_calibration_scene_audit.md'
    path.write_text(doc)
    print('Report:',path,flush=True)
