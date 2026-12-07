import argparse
import hashlib
import html
import json
from collections import Counter
from pathlib import Path
import numpy as np

root = Path("Proj/outputs/explore_b/video_fusion").resolve()
branches = {"raw":"Raw","median":"Median","log_bias":"Log bias","weighted_median":"Weighted median",
            "low_capacity_mean":"Mean gate","low_capacity_tail":"Tail gate"}
metrics = ("abs_rel", "rmse", "d1")

def load(path):
    return json.loads(path.read_text())

def show(method):
    name, _, suffix = method.partition("/")
    return branches.get(name, "Farneback rule" if name == "farneback_rule" else name) + (
        {"unet_guided":" + U","residual_guided_unet":" + R"}.get(suffix, "") if suffix else "")

def summarize(directory, expected, full=True):
    rows = [r for p in sorted((directory/"batches").glob("*.json")) for r in load(p)]
    assert len(set(r["id"] for r in rows)) == len(rows)
    if full:
        assert len(rows) == expected, (directory,len(rows),expected)
    groups = np.array([r["group"] for r in rows])
    a = {k:np.asarray([r["scores"][k] for r in rows]) for k in rows[0]["scores"]}
    valid = a["raw"][:,5] > 0
    assert all(np.array_equal(v[:,5],a["raw"][:,5]) for v in a.values())
    assert all(np.array_equal(v[:,4],a["raw"][:,4]) for v in a.values())
    assert all(np.isfinite(v).all() for v in a.values())
    def calculate(keep, mask_name):
        assert np.any(keep)
        _, inv, counts = np.unique(groups[keep],return_inverse=True,return_counts=True)
        draws = np.random.default_rng(2026).integers(len(counts),size=(2000,len(counts)))
        pixels = keep if mask_name != "all" else np.ones(len(rows),bool)
        def diff(left,right,metric_index=0):
            d = a[left][keep,metric_index]-a[right][keep,metric_index]
            by = np.bincount(inv,weights=d)
            cluster = by[draws].sum(1)/counts[draws].sum(1)
            equal = (by/counts)[draws].mean(1)
            return dict(delta=float(d.mean()), ci=np.quantile(cluster,[.025,.975]).tolist(),
                        group_delta=float((by/counts).mean()), group_ci=np.quantile(equal,[.025,.975]).tolist(),
                        worse=float((d>0).mean()), worse_005=float((d>.005).mean()), p95=float(np.quantile(d,.95)), improving_groups=int((by<0).sum()),
                        worsening_groups=int((by>0).sum()), zero_groups=int((by==0).sum()))
        result = {}
        for k, x in a.items():
            t,tp,gp=x[pixels,3:].sum(axis=0)
            result[k] = dict(zip(metrics,x[keep,:3].mean(0).tolist()),temporal=float(t/tp),coverage=float(tp/gp),
                             vs_raw=diff(k,"raw"),
                             extended_vs_raw={name:diff(k,"raw",i) for i,name in enumerate(metrics) if i},
                             group_abs_rel=float((np.bincount(inv,weights=x[keep,0])/counts).mean()))
            if k.count("/") == 1:
                parent = k.split("/")[0]
                result[k]["vs_parent"] = diff(k,parent)
                result[k]["extended_vs_parent"] = {name:diff(k,parent,i) for i,name in enumerate(metrics) if i}
                if k.endswith("/residual_guided_unet"):
                    result[k]["vs_unet"] = diff(k,k.replace("residual_guided_unet","unet_guided"))
                if k+"/mixed_only" in a:
                    result[k]["vs_mixed"] = diff(k,k+"/mixed_only")
                    result[k]["vs_correction"] = diff(k,k+"/correction_only")
                    result[k]["mixed_vs_parent"] = diff(k+"/mixed_only",k.split("/")[0])
        if "low_capacity_mean" in a:
            result["low_capacity_mean"]["vs_weighted_median"] = diff("low_capacity_mean","weighted_median")
            result["low_capacity_tail"]["vs_weighted_median"] = diff("low_capacity_tail","weighted_median")
        return {"valid_pairs":int(keep.sum()),"groups":len(counts),"metrics":result}
    return {"pairs":len(rows), "routes":dict(Counter(r.get("route","cache") for r in rows)),
            "all":calculate(valid,"all"),
            **({"without_pioneer":calculate(valid & (np.char.find(np.char.lower(groups), "pioneer") < 0),"subset")}
               if np.any(np.char.find(np.char.lower(groups),"pioneer")>=0) else {})}

def table(headers, rows):
    return "<table><thead><tr>"+"".join(f"<th>{html.escape(str(v))}</th>" for v in headers)+"</tr></thead><tbody>"+"".join(
        "<tr>"+"".join(f"<td>{html.escape(str(v))}</td>" for v in row)+"</tr>" for row in rows)+"</tbody></table>"

def metric_row(v):
    return [f"{v['abs_rel']:.6f}",f"{v['rmse']:.6f}",f"{100*v['d1']:.3f}%",f"{v['temporal']:.6f}"]

def ci(x):
    return "["+", ".join(f"{v:+.6f}" for v in x)+"]"

def risk_row(v):
    return [f"{v['delta']:+.6f}", ci(v["ci"]), ci(v["group_ci"]), f"{100*v['worse']:.2f}%",
            f"{100*v['worse_005']:.2f}%",f"{v['p95']:.6f}"]

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args=parser.parse_args()
    output = {}
    for dataset, nd, nt in [("nyuv2",8801,42024),("tum",17967,46949)]:
        run = root/dataset/"seed_2026"
        selection=load(run/"fusion_selection.json")
        frozen_hash=hashlib.sha256((run/"fusion_frozen.pt").read_bytes()).hexdigest()
        result = {"selection":selection,"frozen_sha256":frozen_hash,"scales":load(run.parent/"scales.json")["scales"]}
        for split, expected, matches in [("dev",nd,[run/"frozen_dev_audit"]),("test",nt,sorted((run/"held_out").glob("*")))]:
            directory = next((d for d in matches if (d/"summary.json").exists() and
                              load(d/"identity.json").get("fusion")==frozen_hash),None)
            if directory is None:
                if args.partial:
                    continue
                raise ValueError(f"Missing atomic result for {dataset}/{split}")
            data=summarize(directory,expected)
            data["source"]=str(directory)
            official=load(directory/"summary.json")["metrics"]
            computed=data["all"]["metrics"]
            assert max(abs(computed[k][m]-v[m]) for k,v in official.items() for m in metrics) < 1e-10
            if split=="dev":
                data["train_selection_parity_max"] = max(abs(computed[k][m]-v["dev_metrics"][m])
                    for k,v in selection.items() for m in metrics)
            result[split]=data
        output[dataset]=result
    destination=root/"nyu_tum_seed_2026_comparison"
    destination.mkdir(exist_ok=True)
    (destination/"paired_results.json").write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
    content=['<!doctype html><html lang="zh"><meta charset="utf-8"><title>NYU H5 与 TUM RGB-D 融合结果</title>',
      '<style>body{font:15px/1.5 system-ui;margin:30px;max-width:1650px;color:#19232c}table{border-collapse:collapse;width:100%;margin:15px 0;font-variant-numeric:tabular-nums}td,th{border:1px solid #ccd5dd;padding:6px 8px;text-align:right}td:first-child,th:first-child{text-align:left}th{background:#edf4fa}tr:nth-child(even){background:#f8fafc}p{max-width:1060px}</style>',
      '<h1>NYU H5 与 TUM RGB-D 融合比较</h1><p>Seed 2026。两套数据独立训练，共四个 epoch。U 表示普通 Guided U-Net，R 表示卷积块含残差连接的 Guided U-Net。两者都有前帧混合与深度修正。所有指标使用相同的帧对与 GT；有深度 GT 的当前帧参与均值。时序误差为 GT 补偿后的绝对 log 深度变化误差。</p>',
      '<p>ΔAbsRel = 方法 − 参照。P95 为逐帧 Δ 的分位数。配对 bootstrap 以房间（NYU）或录制（TUM）为单位，2,000 次，未做多重比较校正。主模型按完整 Dev AbsRel 确定。开发集统计用于诊断。两个数据集均仅有一个融合种子。</p>']
    for dataset, d in output.items():
        content.append(f"<h2>{dataset}</h2>")
        content.append("<p>固定倍率 "+html.escape(str(d["scales"]))+"</p>")
        run = root/dataset/"seed_2026"
        training_paths = sorted((run/"fusion_train_epochs").glob("*.json"))
        dev_paths = sorted((run/"fusion_validation").glob("*.json"))
        progress_values = []
        for path in training_paths:
            x = load(path)
            progress_values.append(["Train",path.stem,x["step"],f"{np.mean([v['abs_rel'] for v in x['metrics'].values()]):.6f}"])
        for path in dev_paths:
            x = load(path)
            progress_values.append(["Dev 子集","",int(path.stem),f"{np.mean([v['abs_rel'] for v in x.values()]):.6f}"])
        content.append("<p>训练过程中 12 个头的平均 AbsRel 走势。Dev 子集只用于候选筛选。</p>")
        content.append(table(["分区","Epoch","步","12 头平均 AbsRel"],progress_values))
        pick = min(d["selection"],key=lambda k:d["selection"][k]["dev_abs_rel"])
        selected = d["selection"][pick]
        content.append(f"<p>完整 Dev 选中 {show(pick)}，第 {selected['step']:,} 步，AbsRel {selected['dev_abs_rel']:.6f}。</p>")
        if "test" in d:
            score = d["test"]["all"]["metrics"]
            parent = pick.split("/")[0]
            best = min(score,key=lambda k:score[k]["abs_rel"])
            content.append(f"<p>正式测试主模型 {show(pick)}，AbsRel {score[pick]['abs_rel']:.6f}，父基线 {score[parent]['abs_rel']:.6f}，Raw {score['raw']['abs_rel']:.6f}。测试观察最低 {show(best)}，AbsRel {score[best]['abs_rel']:.6f}。</p>")
        else:
            content.append("<p>正式测试正在运行。此版本仅含已完成的评分。</p>")
        for split in ("dev","test"):
            if split not in d:
                continue
            s=d[split]; a=s["all"]; score=a["metrics"]
            content.append(f"<h3>{split.upper()} · {a['valid_pairs']:,}/{s['pairs']:,} 有效帧对 · {a['groups']} 组</h3>")
            content.append(f"<p>时序覆盖率 {100*score['raw']['coverage']:.3f}%，逐样本时序有效像素数一致。</p>")
            keys=[k for k in score if k.count("/") <= 1]
            content.append(table(["方法","冻结步","AbsRel","RMSE(m)","δ1","时序","组等权 AbsRel",
                                  "对 Raw 退化率","对 Raw P95"],[
                [show(k),d["selection"].get(k,{}).get("step",""),*metric_row(score[k]),f"{score[k]['group_abs_rel']:.6f}",
                 f"{100*score[k]['vs_raw']['worse']:.2f}%",f"{score[k]['vs_raw']['p95']:.6f}"] for k in keys]))
            content.append("<p>单帧校准及 Farneback 对 Raw；融合对同分支单帧父基线。</p>")
            content.append(table(["方法","ΔAbsRel","帧权配对 95% CI","组等权 95% CI","退化率","Δ>0.005","P95"],[
                [show(k),*risk_row(score[k].get("vs_parent",score[k]["vs_raw"]))] for k in keys if k!="raw"]))
            content.append("<p>残差卷积结构与普通 U-Net 的同分支比较。两次训练各自选权重。</p>")
            content.append(table(["输入","R−U ΔAbsRel","帧权配对 95% CI","组等权 95% CI","退化率","Δ>0.005","P95"],[
                [show(k.split("/")[0]),*risk_row(score[k]["vs_unet"])] for k in keys if "vs_unet" in score[k]]))
            content.append("<p>逐帧 gate 相对固定 weighted_median 的增益。</p>")
            content.append(table(["Gate","ΔAbsRel","帧权配对 95% CI","组等权 95% CI","退化率","Δ>0.005","P95"],[
                [show(k),*risk_row(score[k]["vs_weighted_median"])]
                for k in ("low_capacity_mean","low_capacity_tail")]))
            content.append("<p>RMSE 和 δ1 的配对区间。δ1变化以百分点报告。对照与上一张表一致。</p>")
            rows = []
            for k in keys:
                if k == "raw":
                    continue
                ex = score[k].get("extended_vs_parent",score[k]["extended_vs_raw"])
                rmse, d1 = ex["rmse"], ex["d1"]
                rows.append([show(k),f"{rmse['delta']:+.6f}",ci(rmse["ci"]),f"{100*d1['delta']:+.3f}",
                             "["+", ".join(f"{100*x:+.3f}" for x in d1["ci"])+"]"])
            content.append(table(["方法","ΔRMSE(m)","帧权配对 95% CI","Δδ1(百分点)","帧权配对 95% CI"],rows))
            if split=="dev":
                content.append("<p>仅混合将修正置零。仅修正关闭历史混合，保留同次两帧网络预测的修正量。各分量的其他指标保留在配对 JSON。</p>")
                content.append(table(["方法","父基线 AbsRel","仅混合","仅修正","完整","完整−仅混合 CI",
                                      "完整−仅修正 CI"],[
                    [show(k),*[f"{score[name]['abs_rel']:.6f}" for name in (k.split("/")[0],k+"/mixed_only",k+"/correction_only",k)],
                     ci(score[k]["vs_mixed"]["ci"]),ci(score[k]["vs_correction"]["ci"])]
                    for k in keys if "vs_mixed" in score[k]]))
            if "without_pioneer" in s:
                sub=s["without_pioneer"]
                content.append(f"<p>排除名称含 Pioneer 的录制后剩余 {sub['valid_pairs']:,} 个有效帧对和 {sub['groups']} 组。固定原权重。</p>")
                content.append(table(["方法","AbsRel","RMSE(m)","δ1","时序","ΔAbsRel vs Raw","ΔAbsRel vs 父基线"],[
                    [show(k),*metric_row(v),f"{v['vs_raw']['delta']:+.6f}",
                     f"{v['vs_parent']['delta']:+.6f}" if "vs_parent" in v else ""]
                    for k in keys if (v:=sub["metrics"][k])]))
    content.append("<h2>独立逐帧校准的三种子与风险消融</h2><p>这部分按去重帧评分，主表按融合帧对的当前帧评分，数字分别比较。候选 Tail 与冻结后实际启用的 Primary 分开列出。P95 和退化率的参照是固定 Anchor。</p>")
    output["standalone_gates"] = {}
    for dataset in ("nyuv2","tum"):
        gate = root.parent/"video_calibration_low_capacity"/dataset
        summary = load(gate/"seed_comparison/summary.json")
        data = summary["held_out"]
        content.append(f"<h3>{dataset} · {data['frames']:,} 有效帧 · {data['groups']} 组</h3>")
        content.append(table(["三种子设置","平均 AbsRel","样本标准差","最小","最大"],[
            [method,f"{v['mean']:.6f}",f"{v['sample_std']:.8f}",*[f"{x:.6f}" for x in v["range"]]]
            for method,v in summary["seed_stability"].items()]))
        content.append(table(["逐帧策略","AbsRel","RMSE","δ1","相对 Anchor P95","相对 Anchor 退化率"],[
            [key,f"{v['frame_mean']['abs_rel']:.6f}",f"{v['frame_mean']['rmse']:.6f}",
             f"{100*v['frame_mean']['delta1']:.3f}%",f"{v['p95_delta']:.6f}",f"{100*v['worse_fraction']:.2f}%"]
            for key,v in data["policies"].items()]))
        output["standalone_gates"][dataset] = {"source":str(gate/"seed_comparison/summary.json"),
            "seed_stability":summary["seed_stability"],"strengths":summary["strengths"]}
    content.append("<p>历史 Raw-aware 双基线实验的统计与 latent gate 均选择 always_raw。最终逐帧输出相同，不能据此比较特征辨别力。该实验的旧产物已归档记录，当前冻结头使用保留的低容量 gate。</p>")
    (destination/"paired_results.json").write_text(json.dumps(output,ensure_ascii=False,indent=2)+"\n")
    (destination/"comparison.html").write_text("\n".join(content)+"\n")
    print(destination)
    for d,r in ((d,output[d]) for d in ("nyuv2","tum")):
        print(d,[(k, v["all"]["valid_pairs"],v["all"]["groups"]) for k,v in r.items() if k in ("dev","test")])

if __name__=="__main__":
    main()
