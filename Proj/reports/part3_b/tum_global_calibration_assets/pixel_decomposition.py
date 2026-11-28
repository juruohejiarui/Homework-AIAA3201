import json,numpy as np,pandas as pd
from pathlib import Path
from depth_project.data.video_frames import read_frame,fit_image
from explore_b.video.experiment_data import unique_frames,frame_target
from depth_project.io import read_json
from depth_project.paths import PROJECT
rows=unique_frames([r for r in read_json(PROJECT/'outputs/part3_b_video_v2/data.json')['samples'] if r['dataset']=='tum' and r['split']=='test']);lookup={(r['group'],r['previous_id'] if prev else r['current_id']):(r,prev) for r,prev in rows}
p=Path('/tmp/tum_global_audit_20261126/case_details.json');cases=json.loads(p.read_text())
for case in cases:
 r,prev=lookup[case['group'],case['frame']];rgb,gt=read_frame(r,previous=prev);_,mask=fit_image(rgb,(384,512));g=frame_target(gt,mask,[.1,10]);valid=g>0
 with np.load(case['cache']) as f:raw=f['depth'][valid].astype(np.float64)/g[valid].astype(np.float64)
 for k in ['anchor','refit']:
  delta=np.abs(raw*case['scales'][k]-1)-np.abs(raw-1);case[k+'_pixel_changes']={'improved_pixel_fraction':float((delta<0).mean()),'harmed_pixel_fraction':float((delta>0).mean()),'improvement_mass':float(np.maximum(-delta,0).mean()),'harm_mass':float(np.maximum(delta,0).mean()),'mean_abs_change':float(np.abs(delta).mean()),'net_change':float(delta.mean())}
 if case['id'] in ['16','17','18','19','7','1']:
  print(case['id'],'pixel changes',case['anchor_pixel_changes'],'d1 lost/gained',case['anchor_delta1_lost_fraction'],case['anchor_delta1_gained_fraction'])
  for b in case['pixel_bins']:print('  ',b['gt_range'],b['pixels'],'ratio',b['raw_ratio_median'],'Raw',b['raw']['abs_rel'],'Anchor',b['anchor']['abs_rel'])
p.write_text(json.dumps(cases,indent=2)+'\n')
