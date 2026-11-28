"""Generate the human-readable report from saved measurements, without re-inference."""
import sys

from depth_project.course.common import csv_file, read
from depth_project.paths import PROJECT


def build(config):
    root = PROJECT/'outputs/baselines'/config['run']
    folder = PROJECT/'reports/baselines'/config['run']
    result = read(root/'metrics.json')
    eff = {k: read(root/'efficiency'/f'{k}.json') for k in ['da2', 'vda']}
    m = result['models']
    rows = []
    for k in m:
        rows.append({'model': k, 'pair_mean': m[k]['pair_mean_distribution']['mean'],
                     'pair_means_p95': m[k]['pair_mean_distribution']['p95'],
                     'pair_means_max': m[k]['pair_mean_distribution']['max'],
                     'pair_pixel_p95': m[k]['pair_pooled_pixels']['p95'],
                     'trajectory_median': m[k]['triple_pooled_pixels']['median'],
                     'trajectory_p95': m[k]['triple_pooled_pixels']['p95'],
                     'ms_per_frame': eff[k]['ms_per_frame_mean'],
                     'peak_allocated_mib': eff[k]['peak_allocated_mib']})
    csv_file(folder/'summary.csv', rows)
    lines = ['# 指定视频 baseline 复现与时序诊断（2026-11-19）', '',
             '本次已重新运行 DA-V2-Small 逐帧与 VDA-Small 官方离线推理；两份 70 帧 float32 预测与原缓存逐元素完全一致（MAE 和最大差均为 0）。光流、掩码、两项指标、曲线、视频和局部图均为本次生成。', '',
             '| 模型 | aTC 风格均值 ↓ | 帧对均值 P95 ↓ | 帧对均值最大值 ↓ | 像素误差 P95 ↓ | 三帧中位数 ↓ | 三帧 P95 ↓ | ms/帧 | 峰值 allocated MiB |',
             '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        lines.append('| '+r['model']+' | '+' | '.join(f'{v:.6f}' for k, v in r.items() if k != 'model')+' |')
    gain1 = (1-m['vda']['pair_mean_distribution']['mean']/m['da2']['pair_mean_distribution']['mean'])*100
    gain2 = (1-m['vda']['triple_pooled_pixels']['p95']/m['da2']['triple_pooled_pixels']['p95'])*100
    lines += ['', f'在本片与本协议下，VDA 的帧对平均差降低 {gain1:.2f}%，三帧二阶差分 P95 降低 {gain2:.2f}%。这些值描述相对逆深度的时序变化，不能解释为米制精度或官方 TAE。', '',
    '## 课程核对与输入', '',
    '- 权威五页 PDF SHA-256：`ea65076917e87febb0c3c67773b9fc6edf304e2821a74266a03f22ef33abc226`。已核对第 3–5 页的 §5.1、§5.2、§6.2。视频的课程必需部分为定性比较；本表为用户要求的附加代理指标。',
    '- 源视频与本地官方仓库 asset 字节一致，SHA-256：`7268cbecd9806a1e90a416de50dc02e50b4ae01428d5971837cf679dd0c87cb8`。OpenCV 完整解码与 ffprobe 均确认 70 帧、960×540、24 fps。使用帧号 0–69，时间 0–2.875 s，播放时长 70/24≈2.917 s。按已同意的处理保留实际帧数和原帧率，没有补帧到 100。',
    '- 先按 max_res=640 下采样为 640×360；新提取 RGB、帧号、fps 与旧 frames.npz 全部一致，两模型使用同一个数组。读取方式等价于官方 OpenCV fallback。',
    '- 复用现有 `course.experiments.prepare/video`、`course.efficiency.measure`、`models.load_model` 和 `course.common.color/panel`、`course.delivery.movie`；未修改或复制第三方实现。VDA 直接调用官方 `infer_video_depth`，未经过本仓库 streaming 入口。', '',
    '## 模型与性能', '',
    '- DA-V2：vits，官方 commit `a561b849ebae10a6f5ef49e26c83cbbcd36c71bf`；VDA：vits relative，commit `d9ea51a1d7e830d189945d3245ec5c7cffcf2a32`。权重哈希见各模型 identity.json。',
    '- 两者 input_size=518，保持官方 lower_bound / aspect ratio / multiple-of-14 / bicubic、ImageNet mean/std；预测返回 360×640，使用官方 bilinear align_corners=True。实测网络输入分别为 `[1,3,518,924]` 和 `[1,32,3,518,924]`。VDA 保留官方 32 帧窗口、关键帧、重叠插值及窗口尺度/偏移衔接。',
    '- VDA 使用课程与官方默认 CUDA FP16 autocast；DA-V2 延用原 baseline 的 CUDA FP16 autocast。模型参数仍为 FP32，保存为 float32，未对保存预测逐帧归一化。此处“relative depth”为模型原生 relative inverse 表示，亮色表示较近。',
    '- RTX 4090 D；驱动 595.91.07；Python 3.13.16；PyTorch 2.12.0+cu130 / CUDA runtime 13.0；OpenCV 5.0.0；NumPy 2.5.4；CPU threads=4。设备上观察到其他 Python 进程，本次耗时为当前运行条件测量。',
    '- DA-V2 预热 5 帧，VDA 预热 32 帧；各测 3 轮完整 70 帧，轮前后 CUDA synchronize，重置 peak stats。耗时含预处理、推理、输出 resize 和 CPU transfer，排除加载权重、磁盘读写、光流和渲染。VDA 为离线总耗时除以 70，不是逐帧在线延迟。峰值为 PyTorch allocated；每轮 reserved 字节也完整保留。',
    f"- DA-V2 三轮：{[round(r['ms_per_frame'], 4) for r in eff['da2']['rounds']]} ms/帧，均值±总体标准差 {eff['da2']['ms_per_frame_mean']:.4f}±{eff['da2']['ms_per_frame_std']:.4f}；VDA：{[round(r['ms_per_frame'], 4) for r in eff['vda']['rounds']]}，{eff['vda']['ms_per_frame_mean']:.4f}±{eff['vda']['ms_per_frame_std']:.4f}。", '',
    '## 指标定义与掩码', '',
    '整片每模型取全部 70×360×640 浮点预测的 P5、P95（NumPy 默认 linear 分位数），定义 z=(d−P5)/(P95−P5)。不裁剪 z，不逐帧重标定，不将一种模型配准到另一种模型。数值大于 1 合法。', '']
    for k, s in result['scales'].items():
        lines.append(f"- {k}: P5={s['p5']:.9f}, P95={s['p95']:.9f}, range={s['range']:.9f}；z 范围 [{s['normalized_min']:.6f}, {s['normalized_max']:.6f}]。")
    lines += ['', 'RGB 光流在 360×640 灰度帧上用 OpenCV Farnebäck 计算：pyr_scale=.5、levels=5、winsize=25、iterations=5、poly_n=7、poly_sigma=1.5、flags=0。保存 forward[t]：t→t+1、backward[t]：t+1→t，坐标单位为像素。两模型复用同一套光流和掩码。', '',
    '**帧对指标**：在 t 的网格 x 上，q=x+forward[t](x)，通过 bilinear gather 得到 z[t+1](q)。比较 |z[t](x)−z[t+1](q)|。有效掩码要求 q 在闭区间 [0,w−1]×[0,h−1] 内、光流有限，且 ||f(x)+b(q)||²≤.01(||f(x)||²+||b(q)||²)+.5。先对有效像素平均，再对 69 个帧对等权平均。帧对均值 P95/max 与所有有效像素汇总 P95 分开报告。该项没有 RGB 亮度阈值；越界填充值全部由掩码排除。', '',
    '**三帧指标**：以中间帧 t=1…68 的每个 RGB 像素为中心，p=x+backward[t−1](x)、q=x+forward[t](x)。两条链均要求正反方向通过上述 FB 检查，端点的反向有效掩码 bilinear 采样值≥.999；两侧 warped RGB 与中心 RGB 的通道平均绝对差均≤20（0–255）。计算 |z[t−1](p)−2z[t](x)+z[t+1](q)|。68 组三帧的全部有效轨迹样本汇总求中位数/P95；另给逐组三帧统计。这是逐帧二阶差分，没有除以 Δt²，不是物理加速度。', '',
    '所有预测必须有限且 shape/dtype 完全匹配。非有限预测、退化 P95−P5、空有效帧对/轨迹直接报错；不会把无效像素填零后计入均值，也不会悄悄丢帧。图中的白色为无效残差区域。', '',
    f"- 帧对覆盖率：均值 {result['pair_coverage']['mean']:.4%}，最小 {result['pair_coverage']['min']:.4%}，最大 {result['pair_coverage']['max']:.4%}；分母为每帧全部 230400 像素。",
    f"- 三帧轨迹覆盖率：均值 {result['triple_coverage']['mean']:.4%}，最小 {result['triple_coverage']['min']:.4%}，最大 {result['triple_coverage']['max']:.4%}；两模型逐像素掩码完全相同。", '',
    '## 具体观察与局限', '',
    '![逐帧曲线](curves.png)', '',
    '- 帧 0–2：运动列车、细轨道和交叉支架与天空相接。两模型都恢复了结构；车厢与细杆边缘附近仍有局部残差，白色剔除区域沿遮挡、细杆和云边界分布。VDA 并未消除运动边界处的误差。见 [局部图](zoom_000.png) 与 [完整残差图](case_000.png)。',
    '- 帧 65–67：中央支架交叉处与右侧弯轨/树木边界有明显残差。DA-V2 的右下背景和局部结构颜色变化较明显，VDA 更稳定；两者薄结构边界都受到光流和插值影响。帧对 66→67 是 DA-V2 帧对均值最大处。见 [局部图](zoom_066.png) 与 [完整图](case_066.png)。',
    '- 帧 67–69：VDA 的最大帧对均值出现在 68→69，说明片末仍保留运动与结构边界伪影。见 [片末图](case_068.png)。本片的 VDA 逐帧平均差更小，但三帧残差的单像素最大值反而更大（约 2.421 vs 2.142），不能据均值声称所有区域都改善。',
    f"- 两者三帧汇总中位数均为 0。原生预测精确零值占 DA-V2 {result['prediction_zero_fraction']['da2']:.2%}、VDA {result['prediction_zero_fraction']['vda']:.2%}；有效三帧差分精确零值占 {m['da2']['triple_pooled_pixels']['zero_fraction']:.2%} 和 {m['vda']['triple_pooled_pixels']['zero_fraction']:.2%}。大片平坦天空和近常量区域削弱了中位数的区分度，必须同时看 P95、覆盖率、局部图。该统计未用语义天空掩码。",
    '- RGB 光流即使通过 FB 检查，在弱纹理天空、重复支架、快速运动、遮挡及出界附近仍可能错误。双线性采样也会混合细杆和背景。真实纵深变化、视角变化与运动物体本来就可造成一阶变化；加速/非线性纵深变化会造成二阶变化。因此两项指标均混合模型闪烁、真实场景变化和光流误差；本片没有深度 GT 或官方位姿，无法据此评估米制准确率。', '',
    '## 产物与复用边界', '',
    '- 已复查原报告 analysis.md、视频 normalization.json 和 verification.json；原报告视频文件与 outputs 中成品哈希相同。旧报告记录 DA-V2 19.158 ms/帧、VDA 26.178 ms/帧，仅作为历史测量，不混入本次效率表。原始输入沿用已经下载且通过哈希核验的官方文件；旧浮点预测、旧效率结果与已发布报告仅用于核对。旧 identity 中 `models/__init__.py` 和 `models/provenance.py` 与当前工作区哈希不同，已明确记录；实际调用的 DA-V2/VDA/attention/course 推理源码与权重哈希一致，且本次新预测与旧值完全相等。',
    '- `outputs/baselines/'+config['run']+'/`：新预测 `.npy` 和 `.npz`、RGB 帧、源视频、光流、掩码、性能与运行日志、缓存一致性 JSON。',
    '- 本报告目录：summary.csv、metrics.json、pairs.csv（69 行）、triples.csv（68 行）、curves.png、case/zoom 图、H.264 并排视频（70 帧、24 fps）及 records。视频采用同一 INFERNO 色板，每模型整片固定 P1/P99；此显示范围与指标 P5/P95 区分记录。两模型的同色不代表同一米制深度。',
    '- [验证记录](verification.json)检查视频帧数、fps、RGB 面板对应关系和从保存光流/掩码独立重算的指标；[文件清单](manifest.json)给出大小与 SHA-256。测试包含已知平移、反向采样错误、FB 拒绝/出界和线性轨迹二阶差分。未覆盖或修改旧实验与其他工作区改动。', '',
    '## 复现命令', '',
    '在仓库根目录执行；GPU 推理须能访问宿主 CUDA。新复现请复制配置并修改 run 名称，保留独立目录；同一 run 的 infer 已有预测时会复用本次 run，并在 comparison 中标记，效率仍重新测量。', '',
    '```bash',
    'export PYTHONPATH="$PWD/Proj/src"',
    'export MPLCONFIGDIR=/tmp/mpl-baselines',
    'PY=/home/hjr/miniconda3/envs/aiaa3201/bin/python',
    'CFG=Proj/configs/baselines/rollercoaster.json',
    '"$PY" -m depth_project.baselines.run --config "$CFG" --stage audit',
    '"$PY" -m depth_project.baselines.run --config "$CFG" --stage infer --model da2',
    '"$PY" -m depth_project.baselines.run --config "$CFG" --stage infer --model vda',
    '"$PY" -m depth_project.baselines.run --config "$CFG" --stage evaluate',
    '"$PY" -m pytest -q Proj/tests/baselines/test_temporal.py',
    '"$PY" -m depth_project.baselines.report "$CFG"',
    '"$PY" -m depth_project.baselines.verify "$CFG"',
    '```', '',
    '本次对应日志为 records/audit.log、infer_da2.log、infer_vda.log、evaluate.log、tests.log。代码身份、配置、模型版本见 records/environment.json 与原始输出 video/*/identity.json。', '',
    '## 参考', '',
    '- Li et al., *Enforcing Temporal Consistency in Video Depth Estimation*, ICCVW 2021：[论文](https://openaccess.thecvf.com/content/ICCV2021W/PBDL/html/Li_Enforcing_Temporal_Consistency_in_Video_Depth_Estimation_ICCVW_2021_paper.html)、[官方代码](https://github.com/yu-li/TCMonoDepth)。本报告采用其光流对齐绝对变化的思路，增加整片稳健尺度与统一掩码，称为 aTC 风格；不声称与原论文数值协议完全相同。',
    '- Chen et al., *Video Depth Anything*, CVPR 2025：[论文](https://arxiv.org/html/2501.12375v1)、[官方仓库](https://github.com/DepthAnything/Video-Depth-Anything)。论文讨论用重投影 TAE 衡量时序稳定性。本地官方 `benchmark/eval/eval_tae.py` 需要 GT、内参和位姿，并对 GT 做尺度偏移配准；本报告没有这些输入，未调用该 TAE。',
    '- [Depth Anything V2 官方仓库](https://github.com/DepthAnything/Depth-Anything-V2)；OpenCV `calcOpticalFlowFarneback` 和 `remap`；课程指定的官方 davis_rollercoaster.mp4。', '']
    (folder/'README.md').write_text('\n'.join(lines))


if __name__ == '__main__':
    build(read(sys.argv[1] if len(sys.argv) > 1 else PROJECT/'configs/baselines/rollercoaster.json'))
