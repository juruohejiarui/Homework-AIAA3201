from pathlib import Path
import numpy as np,cv2,torch
from tqdm import tqdm
from explore_b.video.experiment_models import ARCHITECTURES,CorrectedGuided,prepare
from explore_b.video.component_cache import fit_image,CANVAS,farneback
from depth_project.models.unidepth import UniDepthAdapter
from explore_b.video.experiment_train import model_key
o=Path('outputs/explore_b/clip_20261207')
o.mkdir(parents=True, exist_ok=True)
rgb=np.load('outputs/baselines/rollercoaster_20261119/video/frames.npz')['frames']
torch.backends.cuda.matmul.allow_tf32=False
cv2.setNumThreads(2)
with torch.inference_mode():
 m=UniDepthAdapter(Path('checkpoints/unidepth-v2-vits14').resolve(),fp32=True)
 heads={}
 for ds in ['nyuv2','tum']:
  weights=torch.load(f'outputs/explore_b/video_fusion/{ds}/seed_2026/fusion_frozen.pt',map_location='cpu',weights_only=False)['models']
  for a,k in zip(ARCHITECTURES,'UR'):
   h=CorrectedGuided(a).cuda().eval()
   h.load_state_dict(weights[model_key('raw',a)])
   heads[ds+k]=h
 preds={k:[] for k in ['raw',*heads]}
 stats=[]
 for i,x in enumerate(tqdm(rgb,ascii=True)):
  im,v=fit_image(x,CANVAS)
  d=fit_image(m.predict(x),CANVAS)[0]
  assert v[48:336].all() and v.sum()==512*288
  def resize(y):return cv2.resize(y[48:336],(640,360))
  preds['raw'].append(resize(d))
  if i:
   f,b=farneback(last,im)
   data=dict(current_rgb=im.transpose(2,0,1),previous_rgb=last.transpose(2,0,1),current_depth=d[None],previous_depth=ld[None],image_valid=v[None],previous_image_valid=v[None],forward=f,backward=b)
   inp,_=prepare(dict(current_gt=None,previous_gt=None,**{k:torch.as_tensor(t,device='cuda')[None] for k,t in data.items()}),1.)
  for k,h in heads.items():
   if i:
    res=h(inp)
    mask=res['visibility']>0
    stats.append([i,k,*[res[z][mask].mean().item() for z in ['historical_weight','correction']],mask.sum().item()/v.sum()])
    preds[k].append(resize(res['depth'][0,0].cpu().numpy()))
   else:preds[k].append(preds['raw'][0])
  last,ld=im,d
 np.savez(o/'depth.npz',**preds)
 np.savetxt(o/'controls.txt',stats,fmt='%s')
