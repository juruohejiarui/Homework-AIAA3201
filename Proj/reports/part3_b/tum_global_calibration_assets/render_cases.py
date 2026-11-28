import hashlib,json,math
from pathlib import Path
import cv2,numpy as np,pandas as pd
from PIL import Image,ImageDraw
from matplotlib import colormaps
from depth_project.io import read_json,file_hash
from depth_project.paths import PROJECT
from depth_project.data.video_frames import read_frame,fit_image
from explore_b.video.experiment_data import unique_frames,frame_target
from explore_b.video.component_cache import ComponentCache,ACTIVE_ROOT
out=Path('/tmp/tum_global_audit_20261126');sel=json.loads((out/'selection.json').read_text());manifest=read_json(PROJECT/'outputs/part3_b_video_v2/data.json');items=unique_frames([r for r in manifest['samples'] if r['dataset']=='tum' and r['split']=='test']);lookup={(r['group'],r['previous_id'] if prev else r['current_id']):(r,prev) for r,prev in items}
source=PROJECT/'outputs/explore_b/video_calibration_low_capacity/tum/seed_comparison';identity=read_json(source/'identity.json');spec=identity['protocol']['depth'];cache=ComponentCache(ACTIVE_ROOT,'depth',spec);table=pd.read_csv(source/'heldout_frames.csv',dtype={'frame':str});df=table.set_index(['group','frame']);results=[]
limits=identity['protocol']['depth_limits'];print('cache',cache.root,'cases',len(sel),flush=True)
def score(p,g):
 r=p/g;return {'abs_rel':float(np.mean(abs(r-1))), 'rmse':float(np.sqrt(np.mean((p-g)**2))),'delta1':float(np.mean((r>.8)&(r<1.25)))}
def color(v,mask,lim,palette):
 a=(colormaps[palette](np.nan_to_num(np.clip(v/lim,0,1)))[...,:3]*255).astype(np.uint8);a[~mask]=25;return a
for i,s in enumerate(sel):
 key=s['group'],s['frame'];r,prev=lookup[key];row=df.loc[key];rgb,gt_native=read_frame(r,previous=prev);rgb,canvasvalid=fit_image(rgb,(384,512));gt=frame_target(gt_native,canvasvalid,limits).astype(np.float64);valid=np.isfinite(gt)&(gt>0)
 path,cacheid,_=cache.binding(r,previous=prev)
 arrays,_=cache.read_bound(path,cacheid);depth=arrays['depth'].astype(np.float64);p=depth[valid];g=gt[valid]
 scales={'raw':1.,'anchor':float(row.anchor_multiplier),'refit':float(row.seed_2026_base_refit_multiplier),'mean':float(row.seed_2026_base_mean_multiplier),'tail':float(row.seed_2026_base_tail_multiplier)}
 ratio=p/g;values=np.divide(g,p,out=np.full_like(g,np.inf),where=p>0);order=np.argsort(values);cum=np.cumsum(ratio[order]);sopt=float(values[order[np.searchsorted(cum,cum[-1]/2)]])
 scales['oracle_frame']=sopt;scores={k:score(p*a,g) for k,a in scales.items()}
 mapping={'raw':'raw','anchor':'anchor','refit':'seed_2026_base_refit','mean':'seed_2026_base_mean','tail':'seed_2026_base_tail'}
 official={k:{m:float(row[tag+'_'+m]) for m in ['abs_rel','rmse','delta1']} for k,tag in mapping.items()}
 errors={k:{m:abs(scores[k][m]-official[k][m]) for m in ['abs_rel','rmse','delta1']} for k in mapping}
 maximum=max(v for rr in errors.values() for v in rr.values());assert maximum<.002,(key,maximum,errors)
 details={'id':str(i+1),'group':s['group'],'frame':s['frame'],'reasons':s['reasons'],'rgb':r['previous_rgb'] if prev else r['current_rgb'],'gt':r['previous_gt'] if prev else r['gt'],'cache':str(path),'source_sha256':{'rgb':file_hash(r['previous_rgb'] if prev else r['current_rgb']),'gt':file_hash(r['previous_gt'] if prev else r['gt'])},'scales':scales,'scores':scores,'official_scores':official,'reconstruction_errors':errors,'maximum_reconstruction_error':maximum,
  'valid_pixels':int(valid.sum()),'gt_fraction':float(valid.mean()),'gt_median':float(np.median(g)),'raw_pred_median_on_gt':float(np.median(p)), 'raw_ratio_quantiles':np.quantile(ratio,[.1,.25,.5,.75,.9]).tolist(),'pixel_bins':[]}
 bins=[.1,.5,1,2,4,10.000001]
 for low,high in zip(bins[:-1],bins[1:]):
  m=(g>=low)&(g<high)
  if m.sum():details['pixel_bins'].append({'gt_range':[low,high],'pixels':int(m.sum()),'raw_ratio_median':float(np.median(ratio[m])),**{k:score(p[m]*a,g[m]) for k,a in scales.items()}})
 old=(ratio>.8)&(ratio<1.25)
 for k in ['anchor','refit']:
  new=(ratio*scales[k]>.8)&(ratio*scales[k]<1.25);details[k+'_delta1_lost_fraction']=float((old&~new).mean());details[k+'_delta1_gained_fraction']=float((~old&new).mean())
 results.append(details)
 # The GT-optimal frame multiplier is diagnostic only and never enters training or model selection.
 panels=[(rgb,'RGB'),(color(gt,valid,8,'turbo'),'Measured GT, 0..8m'),(color(depth,valid,8,'turbo'),'Raw predicted depth, 0..8m'),
  (color(depth*scales['anchor'],valid,8,'turbo'),f"Anchor s={scales['anchor']:.6f}"),(color(depth*scales['refit'],valid,8,'turbo'),f"Refit s={scales['refit']:.6f}"),(color(depth*sopt,valid,8,'turbo'),f"GT frame oracle s={sopt:.3f} (diagnostic)")]
 signed=(colormaps['coolwarm'](np.clip((depth-gt)/2,-1,1)*.5+.5)[...,:3]*255).astype(np.uint8);signed[~valid]=25
 panels.append((signed,'Raw-GT: blue near / red far, +/-2m'))
 for k in ['raw','anchor','refit']:
  panels.append((color(np.abs(depth*scales[k]-gt)/np.maximum(gt,1e-9),valid,1,'magma'),k+' pixel AbsRel, 0..1'))
 panels.extend([(color(depth*scales['mean'],valid,8,'turbo'),f"Mean gate s={scales['mean']:.6f}"),(color(depth*scales['tail'],valid,8,'turbo'),f"Tail gate s={scales['tail']:.6f}")])
 canvas=Image.new('RGB',(1536,947),'white');d=ImageDraw.Draw(canvas);name=s['group'].removeprefix('rgbd_dataset_');d.text((8,5),f"#{i+1} {name} / {s['frame']}    GT coverage={100*valid.mean():.1f}%",fill='black')
 for j,(a,label) in enumerate(panels):
  x=(j%3)*512;y=28+(j//3)*218;d.text((x+5,y+2),label,fill='black');canvas.paste(Image.fromarray(a).resize((256,192)),(x+128,y+20))
 d.text((8,903),'Cache-reconstructed AbsRel: '+' | '.join(f"{k}={scores[k]['abs_rel']:.4f}" for k in scales),fill='black');d.text((8,920),'delta1: '+' | '.join(f"{k}={100*scores[k]['delta1']:.1f}%" for k in scales),fill='black')
 canvas.save(out/f'case_{i+1:02}.png');print(i+1,name,s['frame'],'AR',[(k,round(scores[k]['abs_rel'],4)) for k in ['raw','anchor','refit','oracle_frame']],'GT',round(float(np.median(g)),2),'R',round(float(np.median(ratio)),2),'coverage',round(valid.mean(),3),'reconstruction_delta',maximum,flush=True)
(out/'case_details.json').write_text(json.dumps(results,indent=2)+'\n')
for start in range(0,len(results),20):
 part=results[start:start+20];canvas=Image.new('RGB',(1280,((len(part)+3)//4)*252),'white');d=ImageDraw.Draw(canvas)
 for j,r in enumerate(part):
  x=(j%4)*320;y=(j//4)*252
  with Image.open(out/f"case_{int(r['id']):02}.png") as f:canvas.paste(f.crop((128,48,384,240)).resize((256,192)),(x+32,y+29))
  d.text((x+3,y+2),'#'+r['id']+' '+r['group'].replace('rgbd_dataset_','').replace('_validation','')[:34],fill='black');d.text((x+3,y+15),r['reasons'][0],fill='black');v=r['scores'];d.text((x+3,y+224),f"Raw {v['raw']['abs_rel']:.3f} A {v['anchor']['abs_rel']:.3f} R {v['refit']['abs_rel']:.3f}",fill='black');d.text((x+3,y+237),f"Oracle s={r['scales']['oracle_frame']:.3f}, AR={v['oracle_frame']['abs_rel']:.3f}",fill='black')
 canvas.save(out/f'contact_{start//20}.jpg')
