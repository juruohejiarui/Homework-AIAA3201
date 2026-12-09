# TUM 两个全局倍率校准的失效原因与设计启示

2026-12-09 补充了 [NYU MAT、NYU H5 与 TUM 的有符号 Raw 偏差及全量 ΔAbsRel 区间对照](video_results_20261207/method_analysis.md#有方向的-raw-偏差与校准收益)。原报告采用去重帧，补充报告的性能表采用当前帧对协议。

日期：2026-11-26。用户确认本次的两个方法是固定锚点与重新拟合的固定倍率。本轮只分析既有模型、曲线、逐帧指标和缓存；没有训练、更换倍率、放宽门限或修改正式结果。

## 1. 核心结论

两个方法都把深度统一缩小约 11%，且彼此只差约 0.30%。它们不是两种能力明显不同的校准模型：同一批训练预测、同样的 AbsRel 拟合目标，仅录制权重和离散求解方式有差异。重新拟合没有修复训练/开发与官方 validation 的倍率偏好变化。

失效包含三种不同机制：

1. **过校准**：原始已正确或偏近，统一缩小使大多数像素变差。
2. **局部几何误差互相抵消**：近景/人体/边缘与背景需要不同修正；全图一个倍率的净收益很弱。
3. **仅部分修复大尺度错误**：少数严重过估计帧明显受益，却仍然很差；它们对平均 AbsRel 的贡献足以掩盖多数录制的退化。

TUM 测试集两种方法均为 11 段录制改善、22 段恶化。这个结果不是说所有全局倍率都无效：测试曲线在约 0.951 的全局倍率附近仍有较低误差，但这是使用测试 GT 得到的诊断，不是可拿来替换当前冻结倍率的新结果。

## 2. 两个倍率究竟怎样得到

对像素定义 r=D/G，倍率 s 的 AbsRel 为 |sr−1|。固定锚点对训练帧等权，像素按每帧有效像素数归一化；其最优值是 G/D 的加权中位数，权重包含 D/G。

- **Anchor = 0.8889943361**：训练侧加权中位数，约缩小 11.10%。
- **Refit = 0.8863504563**：同一训练侧有效帧，改为各录制等权后，在既定倍率网格上最小化 AbsRel，约缩小 11.36%。

Refit 并非在测试集重新拟合，也不是利用开发/测试 GT 计算每张图倍率。它相对 Anchor 仅再缩小约 0.297%，因此会在相同的场景中同向改善或同向恶化。

训练帧等权的 Anchor AbsRel 约 0.289618，Refit 约 0.289630；按录制等权时分别约 0.299417、0.299407。Refit 确实优化了自己的目标，但训练目标上的改变只有约 1e-5，无法解决新的录制分布问题。

## 3. 正式测试结果与多数帧退化

使用全部 33 段官方 validation 的 46,805 个有效帧；缺失 GT 的帧没有混入平均。总体指标沿用正式 summary；逐录制和反事实删除分析由 CSV 以 FP64 聚合，末位差异不代表换了预测。

| 方法 | 倍率 | AbsRel↓ | δ1↑ | RMSE(m)↓ |
| --- | --- | --- | --- | --- |
| Raw | 1.000000 | 0.242789 | 70.511% | 0.823438 |
| 固定锚点 | .888994 | 0.245664 | 63.508% | 0.825856 |
| 重新拟合固定倍率 | .886350 | 0.246419 | 63.153% | 0.827177 |

Anchor 有 63.80% 的帧比 Raw 差，Refit 为 64.12%。两者相对 Raw 的 P95 退化分别约 0.09656、0.09893，最差 5% 的平均退化约 0.09959、0.10201。本节退化参照是 Raw，区别于 gate 验收中相对 Anchor 的退化。

移除收益最大的 `freiburg2_pioneer_360_validation` 后，剩余 44,980 帧的 Raw/Anchor/Refit AbsRel 为约 0.18590/0.20078/0.20185；移除收益最大的前三录制后为 0.17266/0.19609/0.19738。少数大收益录制并没有让多数录制变好，只是降低了总体净损害。

![逐录制的两种倍率效果](tum_global_calibration_assets/recording_effects.png)

## 4. 为什么开发选择也没有挡住：倍率偏好发生变化

在当前已存倍率网格上，对每个 split 的 GT 误差曲线做诊断，使用帧等权：

| 数据侧 | 有效帧 | 该侧曲线最低点倍率 | 最低点 AbsRel |
| --- | --- | --- | --- |
| train | 59589 | 0.888994 | 0.289618 |
| dev | 18005 | 0.830958 | 0.403664 |
| test | 46805 | 0.951084 | 0.236614 |

训练、开发、测试分别偏好约 0.889、0.831、0.951。开发集偏好进一步缩小，测试集则偏好明显减轻缩小。以上是同一网格中的 GT 诊断，不是三份可部署方案；尤其不能据此采用测试最优 0.951。

开发侧只有 9 段录制，其中 `pioneer_slam2`、`pioneer_slam3` 共 3,897/18,005 个有效帧（约 21.6%）。在 Anchor 附近，6/9 段录制的损失曲线希望增大倍率；但这两段机器人录制的严重过估计产生很大的反向梯度，推动平均目标继续缩小。两者对平均 dL/dlog(s) 的贡献约 +0.1985、+0.3006，其余录制合计约 −0.3749，净值仍为 +0.1242（正值表示缩小有利）。

这说明“开发平均误差更低”与“多数录制都适合该倍率”并不等价。录制等权已经用于 Refit，但 AbsRel 对大幅过估计的尺度敏感度仍然很高：|sr−1| 对 s 的斜率幅度是 r，极大的 D/G 会产生更大的拉力。单纯改成录制等权，并不能自动消除这种效应。

![训练、开发与测试的全局倍率曲线](tum_global_calibration_assets/loss_curves.png)

## 5. 抽样：改善、恶化、近乎无效

覆盖 34 个帧案例。抽样包括录制净改善/净恶化/净效应最小的代表帧、帧级极端与近中性、δ1 崩塌、近远场景对照、预测统计近邻但校准方向相反的案例。代表帧尽量接近该录制的中位效果，极端案例单独标记；样本不用于估计总体发生率。

下表的三个正式方法直接读取原 CSV；GT 单帧最优倍率及其残差仅用于区分“倍率选错”与“单倍率本身无能为力”。

| 案例 | 类型 | Raw | Anchor | Refit | GT 单帧最优倍率 | GT 单倍率最小误差 |
| --- | --- | --- | --- | --- | --- | --- |
| [#1](tum_global_calibration_assets/case_01.png) | 改善但残差仍很大 | 1.6095 | 1.3199 | 1.3130 | 0.368 | 0.0769 |
| [#3](tum_global_calibration_assets/case_03.png) | 有效整体校正 | 0.1806 | 0.0544 | 0.0519 | 0.846 | 0.0316 |
| [#7](tum_global_calibration_assets/case_07.png) | 原本较准，过校准 | 0.0660 | 0.1637 | 0.1662 | 1.021 | 0.0609 |
| [#8](tum_global_calibration_assets/case_08.png) | 原本偏近，方向错 | 0.2489 | 0.3304 | 0.3324 | 1.287 | 0.0838 |
| [#13](tum_global_calibration_assets/case_13.png) | 原本几乎准确 | 0.0260 | 0.1337 | 0.1363 | 1.022 | 0.0129 |
| [#19](tum_global_calibration_assets/case_19.png) | δ1 阈值崩塌 | 0.1591 | 0.2525 | 0.2547 | 1.188 | 0.0089 |
| [#16](tum_global_calibration_assets/case_16.png) | 局部收益与损害抵消 | 0.3130 | 0.3125 | 0.3137 | 0.949 | 0.2974 |
| [#17](tum_global_calibration_assets/case_17.png) | AbsRel 中性但 δ1 改善 | 0.2395 | 0.2385 | 0.2386 | 0.919 | 0.2382 |
| [#18](tum_global_calibration_assets/case_18.png) | 近远误差混合 | 0.2328 | 0.2337 | 0.2345 | 0.940 | 0.2261 |

### 5.1 明确恶化：对已经准确的预测再缩小

#7 柜体场景 Raw AbsRel 为 0.0660，两个固定倍率提高到 0.1637/0.1662。缓存分解中约 99.53% 的有效像素变差；1–2m GT 区间的预测/GT 中位数约 0.996，本已接近准确，仍被整体缩小。

#13 桌面图 Raw 只有 0.0260，固定校准后约 0.1337/0.1363。#8 大柜体场景需要的是约 1.287 的上调，两个倍率却下调到约 0.89，δ1 从约 34.07% 降到 0.76%/0.75%。这些是校准方向与幅度错误，不需要 GT 透明物体问题来解释。

![原本较准确的柜体被过度校准](tum_global_calibration_assets/case_07.png)

### 5.2 δ1 为什么比 AbsRel 更明显地恶化

δ1 的条件是 0.8 < D/G < 1.25。乘 Anchor 后，原始比例必须满足约 0.89989 < D/G < 1.40608。因此，原来落在 0.8–0.89989 的合格像素会被缩小到不合格；原来 1.25–1.40608 的像素才获得新的通过机会。

#19 是直接例子：无纹理近景平面原始预测/GT 中位数约 0.842。Raw 的 δ1 为 100%，乘固定倍率后比例约 0.748，两个方法的 δ1 都成为 0%。GT 单帧倍率约 1.188 可把 AbsRel 降到约 0.0089；当前方法做了相反方向的修正。

![整体偏近平面的 δ1 崩塌](tum_global_calibration_assets/case_19.png)

### 5.3 近乎无效不代表没有改动

#16 动态人体/桌面帧 Raw/Anchor/Refit 为 0.3130/0.3125/0.3137。像素分解中，Anchor 的改善贡献约 0.05661、损害贡献约 0.05610，净改善只有约 0.00051；平均每像素的绝对误差变化却约 0.11271。它确实大幅改了像素误差，只是互相抵消。

该帧 GT 单倍率 oracle 仍有约 0.2974 的残差，说明不是换一个全局数就能解决。1–2m 人体/边缘区域和2–4m背景的误差变化相反，图中也可见局部形状和边缘不一致。仅凭这些图不能把其贡献进一步归因到运动同步、传感器边缘或模型本身；已能确定的是全局倍率无法同时修复它们。

#17 的 AbsRel 也近乎不变，但 δ1 从约 53.08% 升至 68.35%。所以“无效”必须写清楚是哪个指标，而不能笼统说没有收益。

![局部改善与退化相互抵消](tum_global_calibration_assets/case_16.png)

### 5.4 改善也分“真正修正”与“仍然远远不够”

#3 的 Raw/Anchor/Refit 为 0.1806/0.0544/0.0519，最优单帧倍率约 0.846，两个冻结倍率方向正确，属于真正有用的校正。

#1 机器人大厅地面则为 1.6095/1.3199/1.3130，两个方法虽然改善，δ1 仍为 0%。有效 GT 主要覆盖地面（约47.9%画布），预测/GT 中位数约2.69；GT oracle 倍率约0.368，误差约0.0769。这里11%的缩小只缓解了严重尺度错误。这个 oracle 是诊断，不能据一个测试例子把实际模型的输出范围直接扩展到0.37。

![严重过估计只有部分缓解](tum_global_calibration_assets/case_01.png)

## 6. 对 gate 的更直接证据：现有输入和范围均有限制

### 六个预测统计量不能唯一决定正确倍率

#29 地面与 #30 近桌面的六维预测深度统计，经训练标准差归一化后的距离仅约 0.003。它们的预测深度几乎一致，但 GT 明显不同：

| 案例 | GT 中位深度(m) | GT 区域预测中位深度(m) | Raw AbsRel | Anchor AbsRel | GT 最优倍率 |
| --- | --- | --- | --- | --- | --- |
| #29 | 1.514 | 1.429 | 0.0573 | 0.1620 | 1.049 |
| #30 | 0.559 | 1.478 | 1.6329 | 1.3407 | 0.376 |

相似输入对应相反动作：#29 需要保留 Raw 或轻微上调，#30 需要大幅下调；Mean gate 对两者都给约 0.898，Tail 都约 0.895。这不是简单增加同样六个统计量上的参数数量就能可靠解决的问题。该对近邻没有触发标准化的 ±3 截断，因此不能归咎于截断把不同特征压成相同值。

### 当前参数化无法表达 Raw，冻结强度还进一步缩窄范围

当前 gate 先预测 δ=tanh(h(x))·log(1.1)，再输出 s=a·exp(clamp(αδ,±log(1.1)))，a=0.888994。其范围为：

| 强度 α | 最小倍率 | 最大倍率 |
| --- | --- | --- |
| 0.250 | 0.868062 | 0.910431 |
| 0.475 | 0.849645 | 0.930166 |
| 0.500 | 0.847623 | 0.932385 |
| 1.000 | 0.808177 | 0.977894 |
| 2.000 | 0.808177 | 0.977894 |

Mean 冻结强度为0.25，最大倍率只有0.91043；Tail 为0.475/0.5，最大也只有0.93017/0.93239。即使 α=2，外层截断也使上界停在0.97789，永远达不到Raw的1.0，更不能修复 #8/#19 等需要上调的帧。

当前 seed2026 的实测 Mean 倍率约0.86863–0.91007，Tail 约0.85901–0.92586。即使 gate 发现 Anchor 下调过强，也只能部分撤销。测试诊断的全局最小点0.951甚至超出当前冻结 Mean/Tail 的可表达上界。

现有受限网格的逐帧 GT oracle 平均 AbsRel 约0.18495，说明自适应分配有空间；但54.0%的测试帧已把受限最优倍率推到上边界。它只说明这些帧还想增大倍率，不意味着它们全部都需要超过1.0。

## 7. 下一轮 global calibration 与 gate 的设计启示

### 优先级一：让 Raw 成为真正可选、可表达的基线

- 全局固定方案应显式保留s=1；可以比较 toward-identity 的收缩路径 s(λ)=exp(λ log(s_fit))，λ=0即Raw。不要先强制乘有偏锚点，再要求一个受限gate撤销它。
- Gate可以预测“是否校准”和“校准多少”，或在Raw、固定倍率、双向残差专家间选择；低置信度动作应能精确回到Raw。
- 当前CVaR/验收参照主要是Anchor，Anchor本身已伤害多数帧。后续应同时报告并约束相对Raw、相对固定校准的损害；否则“比Anchor安全”仍可能比Raw差很多。

### 优先级二：改开发验收的代表性和目标，不只放宽P95

- 同时看帧等权、录制/场景等权、组内分位数、最差组和δ1；明确两类风险：少数巨大误差与多数小幅退化。仅优化平均AbsRel会偏好用多数帧的损害换取少数极端帧的大收益。
- 把相同物理布景、采集session或已确认场景族放在同一开发折，避免把多个Pioneer录制视作完全独立场景。当前TUM的普通/validation共享布景，不能将录制数量当成独立房间数。
- 仅增加Raw候选也不保证当前开发集会选它：现有开发平均目标依然偏好更强缩小。应在开发侧预先确定跨组稳定性和退化约束，再使用未参与设计的数据验证，不能采用这里的测试最优倍率。

### 优先级三：补充能辨别绝对尺度的输入，再考虑扩大网络

- 先测试少量RGB/冻结语义特征、预测不确定性、与输入协议兼容的相机信息，以区分“较远地面”和“近距离桌面”等深度统计相似的图像。GT及其有效掩码只能用于监督/诊断，不能作为RGB-only推理输入。
- 用分组冻结探针比较新增信息是否有用；单纯把七参数头换成更大网络而输入不变，不能解决 #29/#30 的近邻歧义。
- 若协议允许，可保留前端预测的相机/置信度用于诊断。现有缓存只有深度，尚不能把明显尺度错误进一步确定为相机估计问题还是场景先验问题。

### 优先级四：局部错误交给空间或几何模块

- 对 #16 这种逐像素误差方向相反、全局oracle仍很差的图，继续调一个倍率收益有限；需要空间残差、边界/遮挡置信度，或两帧几何一致性。
- 两帧融合应在各自独立前端的基础上验证额外收益；gate的倍率抖动也应单独检查，避免把时变全局缩放误当成几何变化。

这些是下一轮预先冻结的设计方向，不是在现有测试上重选模型或放宽准入。两种固定校准的主要问题是过强的统一先验与场景/视角异质性，并非可以只靠增加迭代或再次拟合同一个常数解决。

## 8. 证据、复核范围与完整索引

正式指标来自原联合CSV/summary。可视化和像素分解使用现有缓存重建；原联合评分混合cache/local/DGX三条FP32供数路线，缓存重建与正式数值存在微小差异。本次34帧最大AbsRel差约2.01e-4、RMSE差约5.15e-4m、δ1差约0.0704个百分点；两种固定校准“相对Raw的AbsRel变化量”的复现偏差均小于4.85e-5。因此不替换正式表，不用缓存复现的末位数重新排序方法。

颜色图中黑/深灰为不评分的无效GT；深度统一显示0–8m，超过8m仅在显示时饱和，正式评分没有按此裁剪；AbsRel热图显示0–1。GT单帧oracle及测试侧曲线最低点均只作原因诊断。

[审核输入与哈希](tum_global_calibration_assets/identity.json) · [逐帧数值与像素分解](tum_global_calibration_assets/case_details.json) · [全部录制](tum_global_calibration_assets/recording_results.csv) · [分组曲线斜率](tum_global_calibration_assets/recording_curve_gradients.csv) · [倍率曲线诊断](tum_global_calibration_assets/global_curve_diagnostics.json)

从仓库根目录使用现有项目Python环境，诊断脚本依次为 `analysis_overview.py`、`render_cases.py`、`pixel_decomposition.py`、`render_charts.py`，均位于本报告assets目录，输出到 `/tmp/tum_global_audit_20261126`；不启动网络推理或训练。

### 全部33段录制

| 录制 | 有效帧 | Raw AbsRel | Anchor AbsRel | Refit AbsRel | Anchor ΔAbsRel | Raw δ1 | Anchor δ1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| freiburg2_pioneer_360_validation | 1825 | 1.644964 | 1.351833 | 1.344854 | -0.293131 | 0.40% | 0.81% |
| freiburg3_structure_notexture_near_validation | 1113 | 0.502440 | 0.343658 | 0.339951 | -0.158782 | 10.00% | 26.77% |
| freiburg2_360_kidnap_validation | 1640 | 0.312001 | 0.224656 | 0.223327 | -0.087345 | 53.84% | 66.42% |
| freiburg3_sitting_halfsphere_validation | 948 | 0.238414 | 0.174690 | 0.174121 | -0.063724 | 69.42% | 78.61% |
| freiburg3_sitting_xyz_validation | 832 | 0.185107 | 0.122002 | 0.121628 | -0.063105 | 80.25% | 86.35% |
| freiburg3_sitting_rpy_validation | 757 | 0.211836 | 0.151630 | 0.151193 | -0.060205 | 74.23% | 80.52% |
| freiburg3_sitting_static_validation | 719 | 0.129703 | 0.069988 | 0.071013 | -0.059715 | 93.18% | 93.59% |
| freiburg3_structure_notexture_far_validation | 920 | 0.118900 | 0.086956 | 0.087385 | -0.031943 | 94.52% | 91.73% |
| freiburg2_360_hemisphere_validation | 2007 | 0.319699 | 0.288803 | 0.288442 | -0.030896 | 46.25% | 49.20% |
| freiburg3_walking_xyz_validation | 901 | 0.163283 | 0.145312 | 0.146147 | -0.017971 | 85.34% | 83.22% |
| freiburg1_plant_validation | 1239 | 0.191024 | 0.174150 | 0.174529 | -0.016874 | 74.21% | 72.00% |
| freiburg3_structure_texture_near_validation | 1039 | 0.159752 | 0.164446 | 0.165148 | 0.004694 | 77.27% | 66.88% |
| freiburg3_walking_halfsphere_validation | 1173 | 0.206183 | 0.211357 | 0.212335 | 0.005175 | 77.14% | 69.02% |
| freiburg3_walking_static_validation | 788 | 0.155388 | 0.161350 | 0.162558 | 0.005962 | 87.08% | 85.63% |
| freiburg3_walking_rpy_validation | 781 | 0.250997 | 0.260378 | 0.261140 | 0.009381 | 72.39% | 60.56% |
| freiburg3_nostructure_notexture_near_withloop_validation | 1093 | 0.183461 | 0.193084 | 0.193930 | 0.009623 | 67.49% | 60.53% |
| freiburg2_desk_with_person_validation | 3898 | 0.120840 | 0.132474 | 0.133848 | 0.011635 | 89.85% | 84.08% |
| freiburg1_360_validation | 890 | 0.118145 | 0.136020 | 0.137576 | 0.017875 | 87.09% | 78.18% |
| freiburg2_rpy_validation | 3408 | 0.140016 | 0.162760 | 0.164062 | 0.022744 | 82.31% | 79.00% |
| freiburg3_long_office_household_validation | 2584 | 0.193016 | 0.224188 | 0.225445 | 0.031172 | 75.06% | 56.39% |
| freiburg1_rpy_validation | 957 | 0.123177 | 0.158418 | 0.160151 | 0.035242 | 85.06% | 71.24% |
| freiburg1_room_validation | 2232 | 0.093148 | 0.133475 | 0.135204 | 0.040327 | 94.56% | 81.48% |
| freiburg1_desk2_validation | 620 | 0.078012 | 0.128058 | 0.129927 | 0.050046 | 96.49% | 90.33% |
| freiburg3_nostructure_texture_far_validation | 451 | 0.545295 | 0.595770 | 0.596972 | 0.050475 | 0.00% | 0.00% |
| freiburg1_xyz_validation | 967 | 0.085244 | 0.135751 | 0.137830 | 0.050507 | 94.35% | 83.34% |
| freiburg2_xyz_validation | 3652 | 0.068078 | 0.125461 | 0.127680 | 0.057382 | 96.09% | 91.92% |
| freiburg2_desk_validation | 3440 | 0.134196 | 0.192351 | 0.194271 | 0.058155 | 82.91% | 55.33% |
| freiburg3_structure_texture_far_validation | 763 | 0.446613 | 0.507601 | 0.509055 | 0.060988 | 1.36% | 0.20% |
| freiburg3_nostructure_texture_near_withloop_validation | 1748 | 0.422277 | 0.486356 | 0.487884 | 0.064079 | 1.07% | 0.24% |
| freiburg3_nostructure_notexture_far_validation | 374 | 0.314667 | 0.387030 | 0.388827 | 0.072363 | 22.48% | 9.46% |
| freiburg1_desk_validation | 1115 | 0.100769 | 0.176995 | 0.179187 | 0.076226 | 93.57% | 62.31% |
| freiburg3_large_cabinet_validation | 1002 | 0.253170 | 0.333372 | 0.335303 | 0.080201 | 40.63% | 7.51% |
| freiburg3_cabinet_validation | 929 | 0.073188 | 0.159014 | 0.161487 | 0.085826 | 94.51% | 78.46% |

### 全部34个抽样帧

![抽样联系表1](tum_global_calibration_assets/contact_0.jpg)

![抽样联系表2](tum_global_calibration_assets/contact_1.jpg)

| 案例 | 录制／帧 | 选择依据 | 观察 |
| --- | --- | --- | --- |
| [#1](tum_global_calibration_assets/case_01.png) | freiburg2_pioneer_360_validation / 1311876702.915842 | recording_improved | 机器人大厅/地面，Raw 大幅整体过估计；两个倍率均减轻误差，但残差仍巨大。 |
| [#2](tum_global_calibration_assets/case_02.png) | freiburg3_structure_notexture_near_validation / 1341836921.040589 | recording_improved | 近距离白色几何场景，整体过估计明显；固定缩小有效但力度不足。 |
| [#3](tum_global_calibration_assets/case_03.png) | freiburg2_360_kidnap_validation / 1311875034.973670 | recording_improved | 大厅/植被及运动场景，适当整体缩小能明显改善，属于正确使用校准。 |
| [#4](tum_global_calibration_assets/case_04.png) | freiburg3_structure_texture_near_validation / 1341839431.685733 | recording_ineffective | 录制均值接近抵消，但这一代表帧本身恶化；不能用录制净值推断每一帧不变。 |
| [#5](tum_global_calibration_assets/case_05.png) | freiburg3_walking_halfsphere_validation / 1341846519.040059 | recording_ineffective | 动态人体与办公背景，原预测已较好，仅小幅校准可能有益；0.889 下调过强。 |
| [#6](tum_global_calibration_assets/case_06.png) | freiburg3_walking_static_validation / 1341846274.710046 | recording_ineffective | 动态人体、桌面和背景的局部误差混合，录制平均效果弱，单帧仍可能恶化。 |
| [#7](tum_global_calibration_assets/case_07.png) | freiburg3_cabinet_validation / 1341841421.986544 | recording_worsened | 柜体和地面原本接近正确，绝大多数像素被过度缩小，属于明确的过校准。 |
| [#8](tum_global_calibration_assets/case_08.png) | freiburg3_large_cabinet_validation / 1341841661.954885 | recording_worsened | 大柜体场景原本整体偏近，应上调；两个固定倍率方向相反。 |
| [#9](tum_global_calibration_assets/case_09.png) | freiburg1_desk_validation / 1305033052.233599 | recording_worsened | 桌面、电脑和近景物体，原始已偏近，继续缩小造成退化。 |
| [#10](tum_global_calibration_assets/case_10.png) | freiburg2_pioneer_360_validation / 1311876704.516244 | frame_improved | 极端整体过估计，固定缩小有收益但无法完成所需的大幅修正。 |
| [#11](tum_global_calibration_assets/case_11.png) | freiburg3_long_office_household_validation / 1341848221.326812 | frame_improved | 近距离桌面/纸张，整体尺度严重过估计，固定倍率只能部分缓解。 |
| [#12](tum_global_calibration_assets/case_12.png) | freiburg2_360_hemisphere_validation / 1311875249.564209 | frame_improved | 大厅天花板/窗边，模型绝对尺度偏大，固定倍率改善但残差大。 |
| [#13](tum_global_calibration_assets/case_13.png) | freiburg1_xyz_validation / 1305033300.636262 | frame_worsened | 原始几乎准确的桌面图，固定缩小使 AbsRel 增加约五倍。 |
| [#14](tum_global_calibration_assets/case_14.png) | freiburg1_room_validation / 1305032955.949293 | frame_worsened | 原始几乎准确的房间白板，固定校准额外引入全图尺度偏差。 |
| [#15](tum_global_calibration_assets/case_15.png) | freiburg3_cabinet_validation / 1341841426.678750 | frame_worsened | 原始几乎准确的柜体，固定倍率使大多数像素变差。 |
| [#16](tum_global_calibration_assets/case_16.png) | freiburg3_walking_xyz_validation / 1341846374.921999 | frame_neutral | 动态人体局部误差和背景误差方向不同，改善与损害几乎抵消；GT oracle 单倍率也只能小幅改善。 |
| [#17](tum_global_calibration_assets/case_17.png) | freiburg3_walking_rpy_validation / 1341846715.066087 | frame_neutral | 人体/桌面/远背景的误差方向混合；AbsRel 近乎不变但 δ1 改善，说明“无效”依赖指标。 |
| [#18](tum_global_calibration_assets/case_18.png) | freiburg1_plant_validation / 1305032484.410838 | frame_neutral | 近景物体过估计、远处结构低估共存，下调造成局部收益与损害抵消。 |
| [#19](tum_global_calibration_assets/case_19.png) | freiburg3_nostructure_notexture_near_withloop_validation / 1341841027.878515 | delta1_collapse | 无纹理近景平面原本整体低估；倍率下调将几乎全部原本通过 δ1 的像素推过失败阈值。 |
| [#20](tum_global_calibration_assets/case_20.png) | freiburg3_nostructure_texture_near_withloop_validation / 1341840258.077273 | delta1_collapse | 纹理平面同样整体低估，正确方向应上调；固定缩小造成 δ1 大幅下降。 |
| [#21](tum_global_calibration_assets/case_21.png) | freiburg2_360_hemisphere_validation / 1311875261.868134 | delta1_collapse | 平面场景原始比例仍在 δ1 容忍范围内，下调后大面积越过阈值。 |
| [#22](tum_global_calibration_assets/case_22.png) | freiburg3_structure_notexture_near_validation / 1341836918.192682 | scenario_control | 近白色几何场景，过估计很强，固定校准有效但受单一倍率幅度限制。 |
| [#23](tum_global_calibration_assets/case_23.png) | freiburg3_structure_notexture_far_validation / 1341836849.761425 | scenario_control | 远白色几何场景，本帧需要约 0.875，两个固定倍率恰好接近有效范围。 |
| [#24](tum_global_calibration_assets/case_24.png) | freiburg3_nostructure_notexture_near_withloop_validation / 1341841012.805480 | scenario_control | 近无纹理平面对照，本帧固定倍率接近所需，效果较好。 |
| [#25](tum_global_calibration_assets/case_25.png) | freiburg3_nostructure_notexture_far_validation / 1341840874.850856 | scenario_control | 远无纹理平面对照，本帧实际需上调；与近景对照的方向相反。 |
| [#26](tum_global_calibration_assets/case_26.png) | freiburg3_walking_xyz_validation / 1341846377.233952 | scenario_control | 人体/桌面场景中的改善帧；同一录制也存在接近抵消的其他帧。 |
| [#27](tum_global_calibration_assets/case_27.png) | freiburg1_desk_validation / 1305033049.565494 | scenario_control | 桌面近景偏近，下调恶化；相同物理布景不保证每个视角的倍率相同。 |
| [#28](tum_global_calibration_assets/case_28.png) | freiburg2_xyz_validation / 1311867411.245472 | scenario_control | 桌面原始已准确，固定校准主动引入误差。 |
| [#29](tum_global_calibration_assets/case_29.png) | freiburg1_360_validation / 1305033229.127229 | similar_descriptor_opposite_effect | 地面原预测接近正确；与 #30 的预测统计几乎相同，真实所需倍率却相反。 |
| [#30](tum_global_calibration_assets/case_30.png) | freiburg3_long_office_household_validation / 1341848220.723020 | similar_descriptor_opposite_effect | 近距离桌面被严重预测偏远；与 #29 的六维深度统计几乎一致。 |
| [#31](tum_global_calibration_assets/case_31.png) | freiburg1_360_validation / 1305033206.155555 | similar_descriptor_opposite_effect | 办公室/地面原始误差较低，需轻微上调；与 #32 的预测统计几乎一致。 |
| [#32](tum_global_calibration_assets/case_32.png) | freiburg3_structure_notexture_near_validation / 1341836915.117718 | similar_descriptor_opposite_effect | 近白色场景严重过估计，与 #31 相同的统计量无法可靠决定动作。 |
| [#33](tum_global_calibration_assets/case_33.png) | freiburg3_cabinet_validation / 1341841432.142275 | similar_descriptor_opposite_effect | 柜体场景本应轻微上调，与 #34 的近似预测统计对应不同校准方向。 |
| [#34](tum_global_calibration_assets/case_34.png) | freiburg2_rpy_validation / 1311867625.155036 | similar_descriptor_opposite_effect | 办公桌面过估计与局部形状误差并存，下调改善但全局 oracle 仍留较大残差。 |
