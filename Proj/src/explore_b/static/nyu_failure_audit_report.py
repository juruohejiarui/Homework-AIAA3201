"""Render the NYU material/failure audit from its verified diagnostic records."""
import shutil
from pathlib import Path

from PIL import Image,ImageDraw

from depth_project.io import read_json,write_json
from depth_project.paths import PROJECT

OBSERVATIONS = {
 '35':'透明门：玻璃内侧 GT 比邻近门框更远，预测接近门框平面；全图缩小倍率会进一步加重这一局部低估。',
 '1206':'玻璃茶几与大窗：茶几 ROI 的原始有效深度仅约 15.6%，窗户 ROI 完全缺测；目标包含明显补洞成分。',
 '731':'浴室镜面：镜中景物的 GT 较远，预测较近；所选镜面 ROI 几乎全部有传感器读数，不能归因于补洞。',
 '47':'镜面含人物反射：镜内 GT 与预测指向不同深度，且多数像素有原始读数。',
 '686':'淋浴玻璃：ROI 预测偏近，但邻近瓷砖同样偏近；单凭该图不足以把误差全部归于玻璃目标差异。',
 '14':'反例：窗区预测比 GT 更远；窗口语义并不意味着统一的低估方向。',
 '335':'另一反例：窗区 GT/预测均较远，窗区平均误差方向以预测偏远为主。',
 '555':'暗窗和书柜场景，原始整体误差仅约 0.040；存在窗户不等于高误差。',
 '580':'大窗缺测较多，但窗区预测整体偏远；缩小倍率反而改善整图。',
 '311':'glass pane 标签图，评分掩码内该类仅 3453 像素；大量缺测且预测方向混合，不能用作统一穿透结论。',
 '772':'玻璃相关标注与暗侧门：ROI 缺测严重，填充 GT 的局部解释需与有原始支持的读数分开。',
 '168':'透明小物体所在边桌；全图误差主要表现为整体过估计，小物体不足以解释整图高误差。',
 '194':'玻璃容器位于台面，原始误差较低；作为小透明物体对照，不据标签认定深度目标有歧义。',
 '1412':'玻璃相关标注的餐厅小区域，原始读数充分且预测偏远，作为方向反例。',
 '469':'非透明主导的书房/门廊几何：Raw 中位预测/GT 约 1.45；校准虽降低误差，有限下调幅度仍留下大残差。',
 '88':'书店货架和近远层次，存在显著整体过估计与局部几何误差；校准有改善但残差仍很高。',
 '90':'书店货架、走道的高误差对照；不需要玻璃假设就能出现大误差。',
 '517':'卧室、家具和椅子边界：整体过估计叠加局部几何误差，校准后仍有较大残差。',
 '279':'大教室/办公室远处结构和天花板明显过估计，校准降低误差但未纠正空间几何。',
 '264':'客厅百叶窗与家具，整体过估计明显；百叶窗外观不能直接等同于裸露透明玻璃。',
 '186':'高误差卧室包含镜面局部目标差异，同时其余区域也有明显整体过估计。',
 '1088':'深色卧室和床铺：大面积整体过估计；透明物体并非必要解释。',
 '1250':'回退式救回：原始已接近 GT，固定缩小倍率造成退化；Latent 选择 1.0 恢复 Raw，没有进一步提高原预测。',
 '870':'主动校正救回：厨房整体偏近，Multi 选择上调 1.04366；Bi 只能回退 Raw，空间模型仍以下调为主。',
 '1152':'原本高误差且偏近：固定和空间下调继续恶化，Multi 上调改善；镜面/玻璃并非唯一原因。',
 '1208':'客厅含玻璃茶几及混合深度：全图原始已明显偏近，空间模型继续缩小后退化，Multi 上调改善。',
 '1162':'原始低误差卧室：整体倍率本已合适，Latent 错选 0.92056；虽比 fixed 稍好，仍明显差于 Raw。',
 '1337':'客厅混合深度：Multi 错选上调 1.04366，放大已有局部过估计；空间模型反而改善。',
 '709':'浴室镜面与不透明表面共存，Multi 上调后比 Raw 和 fixed 都差；存在镜面不保证上调是正确动作。',
 '46':'新增退化：近距离洗手台/镜面，整体原始已偏远，Multi 却选择上调 1.04366。',
 '327':'新增退化：教室远墙和窗边预测已偏远，Multi 仍上调；固定下调有效，Bi 回退 Raw。',
 '352':'新增退化：门厅和远处楼梯，原始已偏远，Multi 仍上调；固定倍率更好。',
 '183':'保守回退错失改善：固定倍率有效，Latent 选择 Raw；按退化定义中性，但放弃了明显收益。',
 '414':'空间救回：厨房局部误差方向混合，U-Net Soft ensemble 小幅超过 Raw，Latent 回退 Raw。',
 '9':'办公室不透明墙面、柜子与门口的混合误差：Raw 误差低，Multi 错选上调后进一步退化，空间校正小幅改善。',
}


def table(headers, rows):
    return '\n'.join(['| '+' | '.join(headers)+' |','| '+' | '.join(['---']*len(headers))+' |']+
                     ['| '+' | '.join(str(x) for x in row)+' |' for row in rows])+'\n\n'


def contact_sheets(cases, out):
    for start in range(0,len(cases),30):
        part=cases[start:start+30];canvas=Image.new('RGB',(1440,((len(part)+5)//6)*240),'white');draw=ImageDraw.Draw(canvas)
        for j,r in enumerate(part):
            x=(j%6)*240;y=(j//6)*240
            with Image.open(out/f"case_{r['id']}.png") as source:
                canvas.paste(source.crop((0,45,320,285)).resize((240,180)),(x,y+30))
            draw.text((x+2,y+2),f"#{r['id']} {r['group']}",fill='black')
            draw.text((x+2,y+15),r['reasons'][0].split(':')[0][:35],fill='black')
            s=r['scores'];draw.text((x+2,y+213),f"Raw {s['raw']:.3f} Fixed {s['fixed']:.3f}",fill='black')
            draw.text((x+2,y+226),f"Bi {s['latent_bi']:.3f} Multi+m {s['latent_margin']:.3f} Sp {s['spatial']:.3f}",fill='black')
        canvas.save(out/f'contact_{start//30}.jpg')


def write_report(out):
    cases=read_json(out/'cases.json');by_id={r['id']:r for r in cases};summary=read_json(out/'summary.json')
    transitions={r['method']:r for r in read_json(out/'transitions.json')}
    rois=read_json(out/'roi_measurements.json');meta=read_json(out/'image_sensor_metadata.json')
    contact_sheets(cases,out)
    dst=PROJECT/'reports/part3_b';assets=dst/'nyu_failure_audit_assets';assets.mkdir(exist_ok=True)
    for name in ['summary.json','transitions.csv','sample_selection.json','roi_measurements.json','identity.json','cases.json']:
        shutil.copy2(out/name,assets/name)
    # The complete gallery remains beside canonical NYU results. Keep key visual evidence in the report.
    illustrations=['35','731','1206','14','469','870','1250','1162','1152','1337','46','327','352','183','414']
    for id in illustrations:shutil.copy2(out/f'case_{id}.png',assets/f'case_{id}.png')
    for i in range((len(cases)+29)//30):shutil.copy2(out/f'contact_{i}.jpg',assets/f'contact_{i}.jpg')
    write_json(assets/'visual_observations.json',{id:note for id,note in OBSERVATIONS.items() if id in by_id})
    doc='''# NYU：透明／镜面区域与校准特殊案例审计

日期：2026-11-20。仅检查 NYU 官方 held-out 654 张，不训练、不改预测、不改正式 GT、裁剪或评分掩码。

## 结论

用户观察在部分样本中得到支持：透明门内的 GT 比门框更远，UniDepthV2 预测更接近门框所在平面；镜面也出现 GT 对应反射景物、预测较接近镜面平面的情况。这里的“预测表面”是由 RGB、相邻门框和深度分布判断的几何解释，没有另一次对玻璃平面的独立测量。

三种机制需要区分：**玻璃后的背景／镜中虚像读数、透明或反光区域的传感器缺测与补洞、普通的预测尺度和形状误差**。不能把所有这些区域的误差都归为模型错误，也不能把整张图的大误差都归为 GT 问题。

全量统计显示，原始高误差图并不主要由透明物体解释：原始误差最高的 66 张中，64 张的中位预测/GT >1.02，只有 2 张 <0.98；有原始传感器支持的像素上仍有较大误差。校准后的典型失败还包括错误缩小、错误上调、回退错失改善，以及改善后仍有大残差。

## 1. 核查依据与抽样方式

正式评估使用 MAT 的 `depths`。[NYU 官方说明](https://cs.nyu.edu/~fergus/datasets/nyu_depth_v2.html)明确区分：`depths` 是补洞后的深度，`rawDepths` 是投影至 RGB 平面、补洞前的深度。官方还说明反光和低反照率表面可能产生缺测或异常值。

本次同时读取 RGB、`depths`、`rawDepths`、语义标签、原预测和冻结倍率；在全部 654 张图上统计传感器支持与材料候选区域，重建抽样图的固定、Latent Bi、Latent Multi、Multi+margin 和三种子 U-Net Soft ensemble 深度，逐图核对原始 AbsRel，误差不超过 3e-7。空间 ensemble 共享原前端，不重新运行网络。

'''
    doc+=f"- 原始高误差预先定义为 Raw AbsRel 的最高 10%，阈值 **{summary['raw_high_threshold']:.6f}**，共 **{summary['raw_high_count']} 张**。\n"
    doc+=f"- 共检查 **{summary['selected_images']} 张不同图像**；包含 Raw 最高误差 8 张、材料正反例、分层转换案例，以及全部稀有新增／放大退化案例。\n"
    doc+='- 转换抽样选最大对比和接近中位对比、尽量来自不同物理场景的样本；类别只有 1–3 张时全部保留。抽样用于诊断，不估计总体发生率。\n'
    doc+='- “原本不错但校准后更差”指 Raw 位于最低误差四分位且模型比 Raw 差；它与“fixed 原本不退化、模型却退化”的**新增退化**分别统计，避免混用。\n'
    doc+='- 语义窗口、玻璃器皿只是候选区域，可能包含窗帘、框架或不透明物；不把标签直接当作真实透明材质标注。局部框由 RGB 人工选取，坐标保存在 ROI JSON 中。\n\n'
    doc+='## 2. 透明、镜面与补洞：局部证据\n\n'
    selected_rois=[('35','glass_interior','透明门内部'),('35','door_frame','相邻门框'),('731','mirror_center','镜面中央'),('47','mirror_center','人物反射镜面'),('1206','glass_table','玻璃茶几'),('1206','window','窗户'),('14','window','方向相反的窗区'),('686','shower_glass','淋浴玻璃'),('686','adjacent_tile','邻近瓷砖')]
    rows=[]
    for id,key,label in selected_rois:
        r=next(x for x in rois if x['id']==id and x['roi']==key)
        sensor='无' if r['sensor_median_m'] is None else f"{r['sensor_median_m']:.3f}"
        rows.append([id,label,f"{r['gt_median_m']:.3f}",sensor,f"{r['raw']['pred_median_m']:.3f}",f"{100*r['sensor_valid_fraction']:.1f}%"])
    doc+=table(['图号','局部区域','补洞 GT 中位(m)','有读数处 sensor 中位(m)','预测中位(m)','sensor 有效占比'],rows)
    doc+='各列中位数可能来自不同像素集合，不能直接相减当作配对误差；同像素比较和逐像素误差也保存在 [ROI 数据](nyu_failure_audit_assets/roi_measurements.json) 中。\n\n'
    s=by_id['35']['scores']
    doc+=f"**#35 是最直接的玻璃例子。** 门框 GT/预测约 5.02/4.93 m，玻璃内 GT/预测约 6.18/4.70 m；有原始读数的玻璃像素上，GT/预测中位仍约 6.31/4.80 m，sensor 约 6.33 m。差异不只存在于补洞像素。RGB 中可见门后走廊，深度关系与‘GT 包含后方场景、预测接近玻璃门平面’相符。全图 Raw→fixed→Multi+margin 为 {s['raw']:.4f}→{s['fixed']:.4f}→{s['latent_margin']:.4f}，向下校准并没有修复它。\n\n"
    doc+='![透明门与前后表面深度对照](nyu_failure_audit_assets/case_35.png)\n\n'
    doc+='**#731 属于镜面反射，不能与透射玻璃混为一种材质。** 所选镜面 ROI 的 sensor 有效率约 99.85%，GT 约 3.08 m，预测约 1.66 m；RGB 中该区域是镜中浴帘。这里存在原始传感器支持的表面目标差异。全图仍可因其他区域受益而改善，不能用全图 AbsRel 代替镜面局部结论。\n\n'
    local=next(x for x in rois if x['id']=='731' and x['roi']=='mirror_center');s=by_id['731']['scores']
    doc+=f"例如 #731 的全图 AbsRel 从 {s['raw']:.4f} 降为 {s['latent_margin']:.4f}，镜面 ROI 却从 {local['raw']['abs_rel_filled']:.4f} 升为 {local['latent_margin']['abs_rel_filled']:.4f}：整图优化与镜面局部退化同时发生。\n\n"
    doc+='![镜面与反射景物的目标差异](nyu_failure_audit_assets/case_731.png)\n\n'
    doc+='**#1206 的主要限制是缺测。** 茶几框内只有约 15.6% 有原始读数，窗户框内没有有效原始读数；茶几 GT/预测 3.58/2.56 m 不能全部解释为传感器穿透。**#14 给出反方向例子**：窗区预测 3.39 m，比 GT 的 2.78 m 更远。#686 淋浴玻璃和邻近瓷砖都被预测偏近，也不能把该图全部误差归给玻璃。\n\n'
    doc+='## 3. 全量材料候选统计：不是所有窗户都预测偏近\n\n'
    semrows=[]
    for key,title in [('window','窗口语义'),('mirror','镜面语义'),('glass_pane','玻璃板语义'),('glass_objects','玻璃器物候选')]:
        r=summary['semantics'][key]
        semrows.append([title,r['images'],r['high_error_images'],f"{100*r['image_mean_sensor_valid_fraction']:.1f}%",f"{r['image_mean_roi_absrel']:.4f}",f"{100*r['image_mean_roi_under_fraction']:.1f}%"])
    doc+=table(['候选区域≥300有效像素','图数','其中原始高误差图','sensor 有效率均值','区域 AbsRel 均值','区域预测偏近像素占比均值'],semrows)
    doc+='以上均按含该类的图像等权，类别可重叠；窗口不是裸玻璃真值。镜面局部误差明显较高，且偏近方向更常见；窗口的方向较混合，小玻璃器物通常只占整图一小部分。语义候选总体不能支持“UniDepthV2 一律预测玻璃前表面”的结论。\n\n'
    doc+=table(['图像集合','图数','Raw 全图 AbsRel','原始 sensor 有效率','有 sensor 支持处 AbsRel','缺测／补洞处 AbsRel'],[
        [label,summary['all_pixels'][key]['images'],f"{summary['all_pixels'][key]['image_mean_raw_abs_rel']:.4f}",
         f"{100*summary['all_pixels'][key]['image_mean_sensor_valid_fraction']:.2f}%",
         f"{summary['all_pixels'][key]['image_mean_absrel_sensor_supported']:.4f}",f"{summary['all_pixels'][key]['image_mean_absrel_filled_missing']:.4f}"]
        for key,label in [('all','全部'),('high','原始最高误差10%'),('other','其余')]])
    doc+='这里按 sensor 支持分区后，误差仍对照正式 filled GT；这是附加诊断，不替换 benchmark 指标。高误差图的 sensor 有效率与其余图相近，而且有读数处 AbsRel 仍约 0.284，说明高误差不能主要用补洞解释。\n\n'
    doc+='## 4. 把“救回”“仍然 worse”“本来就难”分开\n\n'
    doc+='设 R=Raw 误差、F=fixed_best 误差、C=校准模型误差。退化始终指 C>R。下表八类互斥，分别加总为 654；“仍退化”再分为比 fixed 减轻、与 fixed 相同、比 fixed 加重。\n\n'
    columns=[('rescued_to_raw','救回到Raw'),('rescued_strict','救回且超越Raw'),('still_worse_reduced','仍退化但减轻'),
        ('still_worse_equal_fixed','仍退化且等于fixed'),('still_worse_amplified','仍退化且加重'),('introduced','新增退化'),
        ('kept_improved_strict','保持严格改善'),('kept_neutral','原fixed不退化但回退Raw')]
    show=[('router/fixed_best','Fixed best'),('router/latent_bi','Latent Bi'),('router/latent_multi','Latent Multi'),
          ('router/latent_multi_margin','Latent Multi+margin'),('router/unet_soft_ensemble','U-Net Soft ensemble'),
          ('router/unet_local_ensemble','U-Net Local ensemble'),('adaptive/unet_gate_ensemble','Adaptive U-Net ensemble')]
    doc+=table(['模型',*[title for _,title in columns]],[[title,*[transitions[key][col] for col,_ in columns]] for key,title in show])
    doc+='**Latent Bi 的 97 张救回全部是回退 Raw，严格优于 Raw 的救回为 0。** Multi+margin 的 90 张救回则分成 44 张回退、46 张严格改善。此前只看“救回总数”容易把安全回退和真正校正混在一起。Multi+margin 仍有 130 张 worse：124 张比 fixed 减轻、3 张比 fixed 更严重，再加 3 张新增退化。\n\n'
    doc+=table(['模型','原始高误差66张：改善/不变/变差','该子集校准后平均AbsRel'],[
        [title,f"{transitions[key]['raw_high_improved']} / {transitions[key]['raw_high_equal']} / {transitions[key]['raw_high_worsened']}",
         f"{transitions[key]['raw_high_abs_rel']:.6f}"] for key,title in show])
    doc+='Raw 在该子集平均为 0.289878。Fixed 的子集均值低于 Latent，并不推翻 Latent 的全测试集优势：最高误差图多为大幅整体过估计，固定下调更强；路由还需要兼顾其他原本准确、偏近或混合误差的图。\n\n'
    doc+='## 5. 特殊案例逐项解释\n\n'
    representative=[('1250','回退式救回'),('870','主动校正救回'),('1162','原来准确，校准后仍worse'),
        ('1152','原本高误差，空间校准继续变差'),('1208','另一原本高误差且空间worse'),
        ('9','原fixed已worse，Multi进一步加重'),('709','原fixed已worse，Multi进一步加重'),('1337','原fixed已worse，Multi进一步加重'),
        ('46','新增退化：浴室'),('327','新增退化：教室'),('352','新增退化：门厅'),
        ('183','不退化但错失明显收益'),('414','空间校准严格救回'),('469','已改善但仍是最高残差'),('88','高误差书店对照')]
    rr=[]
    for id,label in representative:
        s=by_id[id]['scores'];rr.append([f"[#{id}](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_{id}.png)",label,
            *[f'{s[k]:.4f}' for k in ['raw','fixed','latent_bi','latent_margin','spatial']]])
    doc+=table(['图号','情况','Raw','Fixed','Bi','Multi+margin','空间ensemble'],rr)
    doc+='### 上调候选既能修正，也会造成明确错误\n\n'
    doc+='**#870 厨房是成功的上调**：原始中位预测/GT 约 0.936，Multi 选择 1.04366，误差从 0.0712 降至 0.0357。Bi 没有上调候选，只能回退；空间模型仍以下调为主，误差 0.1091。\n\n'
    doc+='![主动上调救回](nyu_failure_audit_assets/case_870.png)\n\n'
    doc+='**全部三张新增退化 #46、#327、#352 都是错误上调**：Raw 中位预测/GT 已分别约 1.156、1.065、1.086，Multi 却选了 1.04366；同三张 Bi 均回退 Raw，空间模型均改善。margin 没有挡住这三个错误。它们覆盖浴室、教室和门厅，并非透明物体单一场景。\n\n'
    doc+='### 原本已经准确，仍然被过度缩小\n\n'
    doc+='**#1162** Raw 已只有 0.0444，预测/GT 中位约 0.955；Latent 选择 0.92056 后误差升为 0.1181。它比 fixed 的 0.1206 好一点，但仍明显 worse。**#1250** 则成功识别相似的整体偏近情况，回退 Raw，消除了 fixed 的损害。这是路由判断是否正确的直接对照。\n\n'
    doc+='![原来准确但被继续缩小](nyu_failure_audit_assets/case_1162.png)\n\n'
    doc+='### 原始高误差图也存在相反方向\n\n'
    doc+='**#1152、#1208 是全部两张原始高误差且空间模型 worse 的图**。Raw 中位预测/GT 约 0.739、0.742，本来就偏近；固定倍率和空间模型继续缩小，Multi 上调则改善。#1152 是卧室家具，#1208 包含玻璃茶几与复杂前后层次，不能由单一种材质解释。\n\n'
    doc+='![高误差且继续错误缩小](nyu_failure_audit_assets/case_1152.png)\n\n'
    doc+='**#469、#88 等“校准后仍然很差”应与 worse 分开**：它们明显优于 Raw，只是残差仍大。#469 的误差从 0.6745 降到约 0.55，原始中位过估计约 45%；现有候选下调约 8%，加上局部几何问题，仍不足以彻底修正。Raw 最高的八张包括书房、书店、卧室、教室、客厅；透明／镜面问题不是必要条件。\n\n'
    doc+='### 另外两类容易被总指标掩盖的情况\n\n'
    doc+='- **#183：安全回退也会错失收益。** fixed 将 0.2165 降至 0.1169，Latent 却保留 Raw；计为中性，不计 worse，但路由放弃了有效校准。\n'
    doc+='- **#414：空间校正可以做全局倍率难以完成的事。** fixed 为 0.0881，Raw 为 0.0443，空间 ensemble 降到 0.0427；Latent 两种路由都回退 Raw。\n\n'
    doc+='## 6. 对当前训练成果的解释\n\n'
    doc+='1. 部分透明／镜面区域确有“评价目标与模型选择的表面不同”的证据，后续解释误差图时应标注这种情况。当前证据最强的是 #35 的门内/门框对照，以及 #731 有充分 sensor 支持的镜面。\n'
    doc+='2. 全局向下校准可能改善不透明区域，却恶化这些本已预测偏近的区域。全图改善不意味着玻璃或镜面区域也改善；局部与整图统计必须分开。\n'
    doc+='3. 主要高误差仍包含大量普通尺度偏差和形状错误。补洞区确实更难，但原始高误差图在有 sensor 支持的位置也有大误差；不能据透明案例否定全部评测。\n'
    doc+='4. 当前最明确的可解释失败是倍率方向错选：本来偏近却缩小、本来偏远却上调。回退安全性、上调收益、空间校正和遗漏收益应分别评价。\n\n'
    doc+='## 7. 完整样本索引与复现\n\n'
    for i in range((len(cases)+29)//30):doc+=f'![分层样本联系表{i+1}](nyu_failure_audit_assets/contact_{i}.jpg)\n\n'
    doc+=table(['图号／完整对照图','物理场景','抽样原因','视觉观察'],[
        [f"[#{r['id']}](../../outputs/explore_b/scale_calibration/nyu/failure_audit/case_{r['id']}.png)",r['group'],
         ', '.join(dict.fromkeys(x.split(':')[0] for x in r['reasons'])),OBSERVATIONS.get(r['id'],'分层抽样对照；完整深度、sensor 支持和误差图见链接。')] for r in cases])
    doc+='数据位于 `outputs/explore_b/scale_calibration/nyu/failure_audit/`：`semantic_regions.json`、`image_sensor_metadata.json`、`roi_measurements.json`、`transitions.json/csv`、`sample_selection.json`、`cases.json`、`summary.json`、`identity.json` 和逐图 PNG。所有原始及 ensemble 结果保持不变。\n\n'
    doc+='```bash\nOMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=Proj/src \\\n/home/hjr/miniconda3/envs/aiaa3201/bin/python -m explore_b.static.nyu_failure_audit\n```\n'
    path=dst/'nyu_failure_audit.md';path.write_text(doc)
    print('Report:',path,flush=True)
