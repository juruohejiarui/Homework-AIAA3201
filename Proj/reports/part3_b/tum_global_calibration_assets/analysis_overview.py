import json,math
from pathlib import Path
import pandas as pd,numpy as np,torch
from scipy.spatial import cKDTree
root=Path('Proj/outputs/explore_b/video_calibration_low_capacity/tum');out=Path('/tmp/tum_global_audit_20261126');out.mkdir(exist_ok=True)
df=pd.read_csv(root/'seed_comparison/heldout_frames.csv',dtype={'frame':str});valid=df.raw_abs_rel.notna();v=df[valid].copy();s=json.loads(Path('Proj/outputs/explore_b/video_fusion/tum/scales.json').read_text());anchor=s['scales']['weighted_median'];refit=float(v.seed_2026_base_refit_multiplier.iloc[0])
print('scales anchor/refit',anchor,refit,'relative difference',refit/anchor-1,'delta1 loss intervals',.8/anchor,.8/refit,'gains',1.25/anchor,1.25/refit,flush=True)
methods={'anchor':'anchor','refit':'seed_2026_base_refit','mean':'seed_2026_base_mean','tail':'seed_2026_base_tail'}
records=[]
for group,g in v.groupby('group'):
 r={'group':group,'n':len(g),'raw_abs_rel':g.raw_abs_rel.mean(),'raw_rmse':g.raw_rmse.mean(),'raw_delta1':g.raw_delta1.mean()}
 for tag,key in methods.items():
  d=g[key+'_abs_rel']-g.raw_abs_rel;r.update({tag+'_abs_rel':g[key+'_abs_rel'].mean(),tag+'_delta':d.mean(),tag+'_worse_fraction':float((d>0).mean()),tag+'_delta1':g[key+'_delta1'].mean()})
 records.append(r)
groupdf=pd.DataFrame(records);groupdf.to_csv(out/'recording_results.csv',index=False)
print('groups optimized/worse anchor',int((groupdf.anchor_delta<0).sum()),int((groupdf.anchor_delta>0).sum()),'refit',int((groupdf.refit_delta<0).sum()),int((groupdf.refit_delta>0).sum()))
print('frame worsened anchor/refit',[(tag,float(((v[key+'_abs_rel']-v.raw_abs_rel)>0).mean())) for tag,key in methods.items()])
print('RECORDINGS by anchor delta')
for r in groupdf.sort_values('anchor_delta').to_dict('records'):print(r['group'].replace('rgbd_dataset_',''),r['n'],*[round(r[k],6) for k in ['raw_abs_rel','anchor_abs_rel','refit_abs_rel','anchor_delta','refit_delta','raw_delta1','anchor_delta1']])
selected={};selection=[]
def add_row(row,reason):
 key=(row['group'],row['frame']);selected.setdefault(key,{'group':row['group'],'frame':row['frame'],'reasons':[]})['reasons'].append(reason)
# Recording effects: three strong improvements, three near-zero effects, three severe deteriorations.
for category,order in [('recording_improved',groupdf.sort_values('anchor_delta').head(3)),('recording_ineffective',groupdf.iloc[np.argsort(abs(groupdf.anchor_delta))[:3]]),('recording_worsened',groupdf.sort_values('anchor_delta',ascending=False).head(3))]:
 for group in order.group:
  g=v[v.group==group];delta=g.anchor_abs_rel-g.raw_abs_rel;row=g.iloc[np.argmin(abs(delta-np.median(delta)))];add_row(row,category)
# Frame-level outcomes, distinguishing small net change from small pixel changes.
for category,mask,priority in [('frame_improved',(v.anchor_abs_rel-v.raw_abs_rel)<-.01,-(v.anchor_abs_rel-v.raw_abs_rel)),
 ('frame_worsened',(v.anchor_abs_rel-v.raw_abs_rel)>.01,v.anchor_abs_rel-v.raw_abs_rel),
 ('frame_neutral',abs(v.anchor_abs_rel-v.raw_abs_rel)<=.001,v.raw_abs_rel),
 ('delta1_collapse',(v.raw_delta1-v.anchor_delta1)>.15,v.raw_delta1-v.anchor_delta1)]:
 g=v[mask].assign(priority=priority[mask]).sort_values('priority',ascending=False);seen=set()
 for _,row in g.iterrows():
  if row.group in seen:continue
  add_row(row,category);seen.add(row.group)
  if len(seen)==3:break
# Include near/far controls sharing the same scenario family.
for suffix in ['freiburg3_structure_notexture_near_validation','freiburg3_structure_notexture_far_validation','freiburg3_nostructure_notexture_near_withloop_validation','freiburg3_nostructure_notexture_far_validation','freiburg3_walking_xyz_validation','freiburg1_desk_validation','freiburg2_xyz_validation']:
 group='rgbd_dataset_'+suffix;g=v[v.group==group].sort_values('frame');add_row(g.iloc[len(g)//2],'scenario_control')
# Existing training/development/test curves give a bounded oracle; do not use it to choose a deployable scale.
curve_stats={};testfeatures=None;testcosts=None
for split in ['train','dev','test']:
 blocks=[torch.load(p,map_location='cpu',weights_only=True) for p in sorted((root/'seed_2026/tables'/split).glob('*.pt'))];x=torch.cat([b['features'] for b in blocks]).numpy();cost=torch.cat([b['costs'] for b in blocks]).numpy();ok=torch.cat([b['valid'] for b in blocks]).numpy();grid=np.linspace(-math.log(1.1),math.log(1.1),193);scales=anchor*np.exp(grid);best=cost[ok].argmin(1);k=np.argmin(abs(scales-refit));curve_stats[split]={'frames':len(x),'valid':int(ok.sum()),'anchor_mean_abs_rel':float(cost[ok,96].mean(dtype=np.float64)),'refit_mean_abs_rel':float(cost[ok,k].mean(dtype=np.float64)),'restricted_per_frame_oracle_abs_rel':float(cost[ok].min(1).mean(dtype=np.float64)),
  'oracle_upper_boundary_fraction':float((best==192).mean()),'oracle_lower_boundary_fraction':float((best==0).mean()),'predicted_feature_means':x[ok].mean(0).tolist()}
 if split=='test':testfeatures=x[ok];testcosts=cost[ok]
 print('CURVE',split,curve_stats[split],flush=True)
# Similar predicted-depth descriptors with opposite calibration outcomes, across different recordings.
a=np.array(v.anchor_abs_rel-v.raw_abs_rel);bad=np.flatnonzero(a>.025);good=np.flatnonzero(a<-.025);freeze=torch.load(root/'seed_2026/low_capacity_gate.pt',map_location='cpu',weights_only=True);xx=np.clip((testfeatures-freeze['mean'].numpy())/freeze['std'].numpy(),-3,3);tree=cKDTree(xx[good]);dist,ind=tree.query(xx[bad],k=min(5,len(good)));pairs=[]
for i in range(len(bad)):
 for j in range(ind.shape[1]):
  b=bad[i];g=good[ind[i,j]]
  if v.iloc[b].group!=v.iloc[g].group:pairs.append((float(dist[i,j]),int(b),int(g)))
pairs.sort();matched=[]
for distance,b,g in pairs[:3]:
 for index in [b,g]:add_row(v.iloc[index],'similar_descriptor_opposite_effect')
 matched.append({'distance':distance,'bad':{'group':v.iloc[b].group,'frame':v.iloc[b].frame,'delta':float(a[b])},'good':{'group':v.iloc[g].group,'frame':v.iloc[g].frame,'delta':float(a[g])}})
print('MATCHED',matched,flush=True)
(out/'selection.json').write_text(json.dumps(list(selected.values()),indent=2)+'\n');(out/'curve_stats.json').write_text(json.dumps(curve_stats,indent=2)+'\n');(out/'similar_descriptors.json').write_text(json.dumps(matched,indent=2)+'\n')
print('selected',len(selected),flush=True)
