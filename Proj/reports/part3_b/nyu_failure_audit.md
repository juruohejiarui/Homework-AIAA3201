# NYU：透明／镜面区域与校准特殊案例审计

日期：2026-11-20。仅检查 NYU 官方 held-out 654 张，不训练、不改预测、不改正式 GT、裁剪或评分掩码。

## 结论

用户观察在部分样本中得到支持：透明门内的 GT 比门框更远，UniDepthV2 预测更接近门框所在平面；镜面也出现 GT 对应反射景物、预测较接近镜面平面的情况。这里的“预测表面”是由 RGB、相邻门框和深度分布判断的几何解释，没有另一次对玻璃平面的独立测量。

三种机制需要区分：**玻璃后的背景／镜中虚像读数、透明或反光区域的传感器缺测与补洞、普通的预测尺度和形状误差**。不能把所有这些区域的误差都归为模型错误，也不能把整张图的大误差都归为 GT 问题。

全量统计显示，原始高误差图并不主要由透明物体解释：原始误差最高的 66 张中，64 张的中位预测/GT >1.02，只有 2 张 <0.98；有原始传感器支持的像素上仍有较大误差。校准后的典型失败还包括错误缩小、错误上调、回退错失改善，以及改善后仍有大残差。

## 1. 核查依据与抽样方式

正式评估使用 MAT 的 `depths`。[NYU 官方说明](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)明确区分：`depths` 是补洞后的深度，`rawDepths` 是投影至 RGB 平面、补洞前的深度。官方还说明反光和低反照率表面可能产生缺测或异常值。

本次同时读取 RGB、`depths`、`rawDepths`、语义标签、原预测和冻结倍率；在全部 654 张图上统计传感器支持与材料候选区域，重建抽样图的固定、Latent Bi、Latent Multi、Multi+margin 和三种子 U-Net Soft ensemble 深度，逐图核对原始 AbsRel，误差不超过 3e-7。空间 ensemble 共享原前端，不重新运行网络。

- 原始高误差预先定义为 Raw AbsRel 的最高 10%，阈值 **0.227105**，共 **66 张**。
- 共检查 **58 张不同图像**；包含 Raw 最高误差 8 张、材料正反例、分层转换案例，以及全部稀有新增／放大退化案例。
- 转换抽样选最大对比和接近中位对比、尽量来自不同物理场景的样本；类别只有 1–3 张时全部保留。抽样用于诊断，不估计总体发生率。
- “原本不错但校准后更差”指 Raw 位于最低误差四分位且模型比 Raw 差；它与“fixed 原本不退化、模型却退化”的**新增退化**分别统计，避免混用。
- 语义窗口、玻璃器皿只是候选区域，可能包含窗帘、框架或不透明物；不把标签直接当作真实透明材质标注。局部框由 RGB 人工选取，坐标保存在 ROI JSON 中。

## 2. 透明、镜面与补洞：局部证据

| 图号 | 局部区域 | 补洞 GT 中位(m) | 有读数处 sensor 中位(m) | 预测中位(m) | sensor 有效占比 |
| --- | --- | --- | --- | --- | --- |
| 35 | 透明门内部 | 6.183 | 6.330 | 4.705 | 44.1% |
| 35 | 相邻门框 | 5.019 | 5.005 | 4.933 | 76.5% |
| 731 | 镜面中央 | 3.077 | 3.074 | 1.658 | 99.9% |
| 47 | 人物反射镜面 | 2.643 | 2.612 | 1.789 | 84.3% |
| 1206 | 玻璃茶几 | 3.577 | 2.891 | 2.563 | 15.6% |
| 1206 | 窗户 | 7.147 | 无 | 6.281 | 0.0% |
| 14 | 方向相反的窗区 | 2.775 | 2.822 | 3.393 | 44.4% |
| 686 | 淋浴玻璃 | 2.560 | 2.557 | 2.182 | 99.1% |
| 686 | 邻近瓷砖 | 3.542 | 3.531 | 2.972 | 92.0% |

各列中位数可能来自不同像素集合，不能直接相减当作配对误差；同像素比较和逐像素误差也保存在 [ROI 数据](nyu_failure_audit_assets/roi_measurements.json) 中。

**#35 是最直接的玻璃例子。** 门框 GT/预测约 5.02/4.93 m，玻璃内 GT/预测约 6.18/4.70 m；有原始读数的玻璃像素上，GT/预测中位仍约 6.31/4.80 m，sensor 约 6.33 m。差异不只存在于补洞像素。RGB 中可见门后走廊，深度关系与‘GT 包含后方场景、预测接近玻璃门平面’相符。全图 Raw→fixed→Multi+margin 为 0.0823→0.1142→0.1122，向下校准并没有修复它。

![透明门与前后表面深度对照](nyu_failure_audit_assets/case_35.png)

**#731 属于镜面反射，不能与透射玻璃混为一种材质。** 所选镜面 ROI 的 sensor 有效率约 99.85%，GT 约 3.08 m，预测约 1.66 m；RGB 中该区域是镜中浴帘。这里存在原始传感器支持的表面目标差异。全图仍可因其他区域受益而改善，不能用全图 AbsRel 代替镜面局部结论。

例如 #731 的全图 AbsRel 从 0.3396 降为 0.2889，镜面 ROI 却从 0.4614 升为 0.5042：整图优化与镜面局部退化同时发生。

![镜面与反射景物的目标差异](nyu_failure_audit_assets/case_731.png)

**#1206 的主要限制是缺测。** 茶几框内只有约 15.6% 有原始读数，窗户框内没有有效原始读数；茶几 GT/预测 3.58/2.56 m 不能全部解释为传感器穿透。**#14 给出反方向例子**：窗区预测 3.39 m，比 GT 的 2.78 m 更远。#686 淋浴玻璃和邻近瓷砖都被预测偏近，也不能把该图全部误差归给玻璃。

## 3. 全量材料候选统计：不是所有窗户都预测偏近

| 候选区域≥300有效像素 | 图数 | 其中原始高误差图 | sensor 有效率均值 | 区域 AbsRel 均值 | 区域预测偏近像素占比均值 |
| --- | --- | --- | --- | --- | --- |
| 窗口语义 | 179 | 14 | 42.7% | 0.1229 | 38.5% |
| 镜面语义 | 59 | 8 | 56.2% | 0.2563 | 70.0% |
| 玻璃板语义 | 1 | 0 | 12.0% | 0.1253 | 16.2% |
| 玻璃器物候选 | 11 | 1 | 40.8% | 0.1508 | 18.7% |

以上均按含该类的图像等权，类别可重叠；窗口不是裸玻璃真值。镜面局部误差明显较高，且偏近方向更常见；窗口的方向较混合，小玻璃器物通常只占整图一小部分。语义候选总体不能支持“UniDepthV2 一律预测玻璃前表面”的结论。

| 图像集合 | 图数 | Raw 全图 AbsRel | 原始 sensor 有效率 | 有 sensor 支持处 AbsRel | 缺测／补洞处 AbsRel |
| --- | --- | --- | --- | --- | --- |
| 全部 | 654 | 0.1294 | 87.51% | 0.1228 | 0.1684 |
| 原始最高误差10% | 66 | 0.2899 | 87.37% | 0.2835 | 0.3261 |
| 其余 | 588 | 0.1114 | 87.52% | 0.1047 | 0.1507 |

这里按 sensor 支持分区后，误差仍对照正式 filled GT；这是附加诊断，不替换 benchmark 指标。高误差图的 sensor 有效率与其余图相近，而且有读数处 AbsRel 仍约 0.284，说明高误差不能主要用补洞解释。

## 4. 把“救回”“仍然 worse”“本来就难”分开

设 R=Raw 误差、F=fixed_best 误差、C=校准模型误差。退化始终指 C>R。下表八类互斥，分别加总为 654；“仍退化”再分为比 fixed 减轻、与 fixed 相同、比 fixed 加重。

| 模型 | 救回到Raw | 救回且超越Raw | 仍退化但减轻 | 仍退化且等于fixed | 仍退化且加重 | 新增退化 | 保持严格改善 | 原fixed不退化但回退Raw |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Fixed best | 0 | 0 | 0 | 217 | 0 | 0 | 437 | 0 |
| Latent Bi | 97 | 0 | 120 | 0 | 0 | 0 | 397 | 40 |
| Latent Multi | 44 | 47 | 123 | 0 | 3 | 3 | 415 | 19 |
| Latent Multi+margin | 44 | 46 | 124 | 0 | 3 | 3 | 415 | 19 |
| U-Net Soft ensemble | 0 | 47 | 170 | 0 | 0 | 0 | 437 | 0 |
| U-Net Local ensemble | 0 | 39 | 178 | 0 | 0 | 0 | 437 | 0 |
| Adaptive U-Net ensemble | 0 | 46 | 171 | 0 | 0 | 0 | 437 | 0 |

**Latent Bi 的 97 张救回全部是回退 Raw，严格优于 Raw 的救回为 0。** Multi+margin 的 90 张救回则分成 44 张回退、46 张严格改善。此前只看“救回总数”容易把安全回退和真正校正混在一起。Multi+margin 仍有 130 张 worse：124 张比 fixed 减轻、3 张比 fixed 更严重，再加 3 张新增退化。

| 模型 | 原始高误差66张：改善/不变/变差 | 该子集校准后平均AbsRel |
| --- | --- | --- |
| Fixed best | 64 / 0 / 2 | 0.199428 |
| Latent Bi | 60 / 6 / 0 | 0.204611 |
| Latent Multi | 63 / 3 / 0 | 0.204173 |
| Latent Multi+margin | 63 / 3 / 0 | 0.203689 |
| U-Net Soft ensemble | 64 / 0 / 2 | 0.228784 |
| U-Net Local ensemble | 64 / 0 / 2 | 0.228344 |
| Adaptive U-Net ensemble | 64 / 0 / 2 | 0.232806 |

Raw 在该子集平均为 0.289878。Fixed 的子集均值低于 Latent，并不推翻 Latent 的全测试集优势：最高误差图多为大幅整体过估计，固定下调更强；路由还需要兼顾其他原本准确、偏近或混合误差的图。

## 5. 特殊案例逐项解释

| 图号 | 情况 | Raw | Fixed | Bi | Multi+margin | 空间ensemble |
| --- | --- | --- | --- | --- | --- | --- |
| [#1250](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1250.png) | 回退式救回 | 0.0451 | 0.1231 | 0.0451 | 0.0451 | 0.0965 |
| [#870](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_870.png) | 主动校正救回 | 0.0712 | 0.1451 | 0.0712 | 0.0357 | 0.1091 |
| [#1162](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1162.png) | 原来准确，校准后仍worse | 0.0444 | 0.1206 | 0.1181 | 0.1181 | 0.0909 |
| [#1152](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1152.png) | 原本高误差，空间校准继续变差 | 0.2586 | 0.3194 | 0.2586 | 0.2262 | 0.3004 |
| [#1208](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1208.png) | 另一原本高误差且空间worse | 0.2370 | 0.2970 | 0.2370 | 0.2058 | 0.2516 |
| [#9](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_9.png) | 原fixed已worse，Multi进一步加重 | 0.0583 | 0.0722 | 0.0583 | 0.0786 | 0.0527 |
| [#709](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_709.png) | 原fixed已worse，Multi进一步加重 | 0.0630 | 0.0695 | 0.0630 | 0.0906 | 0.0641 |
| [#1337](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1337.png) | 原fixed已worse，Multi进一步加重 | 0.0671 | 0.0760 | 0.0671 | 0.1018 | 0.0587 |
| [#46](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_46.png) | 新增退化：浴室 | 0.1666 | 0.0927 | 0.1666 | 0.2079 | 0.1105 |
| [#327](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_327.png) | 新增退化：教室 | 0.1545 | 0.1277 | 0.1545 | 0.1915 | 0.1399 |
| [#352](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_352.png) | 新增退化：门厅 | 0.0826 | 0.0379 | 0.0826 | 0.1171 | 0.0670 |
| [#183](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_183.png) | 不退化但错失明显收益 | 0.2165 | 0.1169 | 0.2165 | 0.2165 | 0.1549 |
| [#414](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_414.png) | 空间校准严格救回 | 0.0443 | 0.0881 | 0.0443 | 0.0443 | 0.0427 |
| [#469](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_469.png) | 已改善但仍是最高残差 | 0.6745 | 0.5473 | 0.5513 | 0.5513 | 0.5796 |
| [#88](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_88.png) | 高误差书店对照 | 0.4575 | 0.3839 | 0.3861 | 0.3861 | 0.4366 |

### 上调候选既能修正，也会造成明确错误

**#870 厨房是成功的上调**：原始中位预测/GT 约 0.936，Multi 选择 1.04366，误差从 0.0712 降至 0.0357。Bi 没有上调候选，只能回退；空间模型仍以下调为主，误差 0.1091。

![主动上调救回](nyu_failure_audit_assets/case_870.png)

**全部三张新增退化 #46、#327、#352 都是错误上调**：Raw 中位预测/GT 已分别约 1.156、1.065、1.086，Multi 却选了 1.04366；同三张 Bi 均回退 Raw，空间模型均改善。margin 没有挡住这三个错误。它们覆盖浴室、教室和门厅，并非透明物体单一场景。

### 原本已经准确，仍然被过度缩小

**#1162** Raw 已只有 0.0444，预测/GT 中位约 0.955；Latent 选择 0.92056 后误差升为 0.1181。它比 fixed 的 0.1206 好一点，但仍明显 worse。**#1250** 则成功识别相似的整体偏近情况，回退 Raw，消除了 fixed 的损害。这是路由判断是否正确的直接对照。

![原来准确但被继续缩小](nyu_failure_audit_assets/case_1162.png)

### 原始高误差图也存在相反方向

**#1152、#1208 是全部两张原始高误差且空间模型 worse 的图**。Raw 中位预测/GT 约 0.739、0.742，本来就偏近；固定倍率和空间模型继续缩小，Multi 上调则改善。#1152 是卧室家具，#1208 包含玻璃茶几与复杂前后层次，不能由单一种材质解释。

![高误差且继续错误缩小](nyu_failure_audit_assets/case_1152.png)

**#469、#88 等“校准后仍然很差”应与 worse 分开**：它们明显优于 Raw，只是残差仍大。#469 的误差从 0.6745 降到约 0.55，原始中位过估计约 45%；现有候选下调约 8%，加上局部几何问题，仍不足以彻底修正。Raw 最高的八张包括书房、书店、卧室、教室、客厅；透明／镜面问题不是必要条件。

### 另外两类容易被总指标掩盖的情况

- **#183：安全回退也会错失收益。** fixed 将 0.2165 降至 0.1169，Latent 却保留 Raw；计为中性，不计 worse，但路由放弃了有效校准。
- **#414：空间校正可以做全局倍率难以完成的事。** fixed 为 0.0881，Raw 为 0.0443，空间 ensemble 降到 0.0427；Latent 两种路由都回退 Raw。

## 6. 对当前训练成果的解释

1. 部分透明／镜面区域确有“评价目标与模型选择的表面不同”的证据，后续解释误差图时应标注这种情况。当前证据最强的是 #35 的门内/门框对照，以及 #731 有充分 sensor 支持的镜面。
2. 全局向下校准可能改善不透明区域，却恶化这些本已预测偏近的区域。全图改善不意味着玻璃或镜面区域也改善；局部与整图统计必须分开。
3. 主要高误差仍包含大量普通尺度偏差和形状错误。补洞区确实更难，但原始高误差图在有 sensor 支持的位置也有大误差；不能据透明案例否定全部评测。
4. 当前最明确的可解释失败是倍率方向错选：本来偏近却缩小、本来偏远却上调。回退安全性、上调收益、空间校正和遗漏收益应分别评价。

## 7. 完整样本索引与复现

![分层样本联系表1](nyu_failure_audit_assets/contact_0.jpg)

![分层样本联系表2](nyu_failure_audit_assets/contact_1.jpg)

| 图号／完整对照图 | 物理场景 | 抽样原因 | 视觉观察 |
| --- | --- | --- | --- |
| [#9](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_9.png) | office_0005 | still_worse_amplified | 办公室不透明墙面、柜子与门口的混合误差：Raw 误差低，Multi 错选上调后进一步退化，空间校正小幅改善。 |
| [#14](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_14.png) | office_0007 | visually_reviewed_material | 反例：窗区预测比 GT 更远；窗口语义并不意味着统一的低估方向。 |
| [#35](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_35.png) | office_0014 | visually_reviewed_material | 透明门：玻璃内侧 GT 比邻近门框更远，预测接近门框平面；全图缩小倍率会进一步加重这一局部低估。 |
| [#46](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_46.png) | bathroom_0003 | introduced, all_latent_new_harm | 新增退化：近距离洗手台/镜面，整体原始已偏远，Multi 却选择上调 1.04366。 |
| [#47](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_47.png) | bathroom_0004 | visually_reviewed_material | 镜面含人物反射：镜内 GT 与预测指向不同深度，且多数像素有原始读数。 |
| [#88](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_88.png) | bookstore_0001 | top8_raw_error | 书店货架和近远层次，存在显著整体过估计与局部几何误差；校准有改善但残差仍很高。 |
| [#90](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_90.png) | bookstore_0001 | top8_raw_error | 书店货架、走道的高误差对照；不需要玻璃假设就能出现大误差。 |
| [#168](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_168.png) | living_room_0013 | visually_reviewed_material | 透明小物体所在边桌；全图误差主要表现为整体过估计，小物体不足以解释整图高误差。 |
| [#183](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_183.png) | bedroom_0006 | kept_neutral | 保守回退错失改善：固定倍率有效，Latent 选择 Raw；按退化定义中性，但放弃了明显收益。 |
| [#186](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_186.png) | bedroom_0006 | top8_raw_error | 高误差卧室包含镜面局部目标差异，同时其余区域也有明显整体过估计。 |
| [#189](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_189.png) | bedroom_0007 | kept_improved_strict | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#194](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_194.png) | kitchen_0002 | visually_reviewed_material | 玻璃容器位于台面，原始误差较低；作为小透明物体对照，不据标签认定深度目标有歧义。 |
| [#264](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_264.png) | living_room_0021 | top8_raw_error | 客厅百叶窗与家具，整体过估计明显；百叶窗外观不能直接等同于裸露透明玻璃。 |
| [#279](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_279.png) | study_room_0006 | top8_raw_error | 大教室/办公室远处结构和天花板明显过估计，校准降低误差但未纠正空间几何。 |
| [#300](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_300.png) | classroom_0008 | raw_high_improved_but_high_residual | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#311](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_311.png) | classroom_0014 | visually_reviewed_material | glass pane 标签图，评分掩码内该类仅 3453 像素；大量缺测且预测方向混合，不能用作统一穿透结论。 |
| [#312](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_312.png) | classroom_0015 | rescued_to_raw | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#315](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_315.png) | classroom_0017 | initially_good_calibrated_worse | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#325](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_325.png) | classroom_0023 | raw_high_improved_but_high_residual | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#327](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_327.png) | classroom_0023 | introduced, all_latent_new_harm | 新增退化：教室远墙和窗边预测已偏远，Multi 仍上调；固定下调有效，Bi 回退 Raw。 |
| [#329](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_329.png) | classroom_0024 | kept_improved_strict | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#335](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_335.png) | computer_lab_0001 | visually_reviewed_material | 另一反例：窗区 GT/预测均较远，窗区平均误差方向以预测偏远为主。 |
| [#352](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_352.png) | foyer_0001 | introduced, all_latent_new_harm | 新增退化：门厅和远处楼梯，原始已偏远，Multi 仍上调；固定倍率更好。 |
| [#414](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_414.png) | office_kitchen_0002 | rescued_strict | 空间救回：厨房局部误差方向混合，U-Net Soft ensemble 小幅超过 Raw，Latent 回退 Raw。 |
| [#431](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_431.png) | playroom_0005 | still_worse_reduced | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#469](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_469.png) | study_0001 | kept_improved_strict, raw_high_improved_but_high_residual, top8_raw_error | 非透明主导的书房/门廊几何：Raw 中位预测/GT 约 1.45；校准虽降低误差，有限下调幅度仍留下大残差。 |
| [#517](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_517.png) | bedroom_0133 | top8_raw_error | 卧室、家具和椅子边界：整体过估计叠加局部几何误差，校准后仍有较大残差。 |
| [#537](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_537.png) | bedroom_0139 | kept_improved_strict | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#555](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_555.png) | home_office_0014 | visually_reviewed_material | 暗窗和书柜场景，原始整体误差仅约 0.040；存在窗户不等于高误差。 |
| [#580](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_580.png) | living_room_0081 | visually_reviewed_material | 大窗缺测较多，但窗区预测整体偏远；缩小倍率反而改善整图。 |
| [#686](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_686.png) | bathroom_0025 | visually_reviewed_material | 淋浴玻璃：ROI 预测偏近，但邻近瓷砖同样偏近；单凭该图不足以把误差全部归于玻璃目标差异。 |
| [#709](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_709.png) | bathroom_0037 | still_worse_amplified | 浴室镜面与不透明表面共存，Multi 上调后比 Raw 和 fixed 都差；存在镜面不保证上调是正确动作。 |
| [#731](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_731.png) | bathroom_0046 | visually_reviewed_material | 浴室镜面：镜中景物的 GT 较远，预测较近；所选镜面 ROI 几乎全部有传感器读数，不能归因于补洞。 |
| [#734](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_734.png) | bathroom_0047 | still_worse_reduced | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#762](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_762.png) | kitchen_0022 | still_worse_reduced | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#772](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_772.png) | kitchen_0024 | visually_reviewed_material | 玻璃相关标注与暗侧门：ROI 缺测严重，填充 GT 的局部解释需与有原始支持的读数分开。 |
| [#777](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_777.png) | kitchen_0025 | still_worse_reduced | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#782](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_782.png) | kitchen_0026 | kept_neutral | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#802](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_802.png) | kitchen_0030 | rescued_strict | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#821](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_821.png) | kitchen_0034 | kept_improved_strict | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#837](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_837.png) | kitchen_0039 | kept_neutral | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#857](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_857.png) | kitchen_0044 | still_worse_reduced | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#870](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_870.png) | kitchen_0046 | rescued_strict | 主动校正救回：厨房整体偏近，Multi 选择上调 1.04366；Bi 只能回退 Raw，空间模型仍以下调为主。 |
| [#919](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_919.png) | bedroom_0027 | initially_good_calibrated_worse | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#970](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_970.png) | bedroom_0048 | initially_good_calibrated_worse | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#1034](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1034.png) | bedroom_0068 | kept_improved_strict | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#1082](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1082.png) | bedroom_0085 | initially_good_calibrated_worse | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#1088](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1088.png) | bedroom_0087 | top8_raw_error | 深色卧室和床铺：大面积整体过估计；透明物体并非必要解释。 |
| [#1152](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1152.png) | bedroom_0110 | rescued_strict, raw_high_still_worse | 原本高误差且偏近：固定和空间下调继续恶化，Multi 上调改善；镜面/玻璃并非唯一原因。 |
| [#1162](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1162.png) | bedroom_0114 | initially_good_calibrated_worse | 原始低误差卧室：整体倍率本已合适，Latent 错选 0.92056；虽比 fixed 稍好，仍明显差于 Raw。 |
| [#1181](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1181.png) | bedroom_0122 | still_worse_reduced | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#1206](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1206.png) | living_room_0027 | visually_reviewed_material | 玻璃茶几与大窗：茶几 ROI 的原始有效深度仅约 15.6%，窗户 ROI 完全缺测；目标包含明显补洞成分。 |
| [#1208](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1208.png) | living_room_0027 | raw_high_still_worse | 客厅含玻璃茶几及混合深度：全图原始已明显偏近，空间模型继续缩小后退化，Multi 上调改善。 |
| [#1250](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1250.png) | living_room_0041 | rescued_to_raw | 回退式救回：原始已接近 GT，固定缩小倍率造成退化；Latent 选择 1.0 恢复 Raw，没有进一步提高原预测。 |
| [#1280](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1280.png) | living_room_0049 | rescued_to_raw | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#1337](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1337.png) | living_room_0079 | still_worse_amplified | 客厅混合深度：Multi 错选上调 1.04366，放大已有局部过估计；空间模型反而改善。 |
| [#1353](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1353.png) | dining_room_0005 | raw_high_improved_but_high_residual | 分层抽样对照；完整深度、sensor 支持和误差图见链接。 |
| [#1412](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_1412.png) | dining_room_0026 | visually_reviewed_material | 玻璃相关标注的餐厅小区域，原始读数充分且预测偏远，作为方向反例。 |

数据位于 `outputs/explore_b/scale_calibration/nyu/failure_audit/`：`semantic_regions.json`、`image_sensor_metadata.json`、`roi_measurements.json`、`transitions.json/csv`、`sample_selection.json`、`cases.json`、`summary.json`、`identity.json` 和逐图 PNG。所有原始及 ensemble 结果保持不变。

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src \
/home/hjr/miniconda3/envs/aiaa3201/bin/python -m explore_b.static.nyu_failure_audit
```
