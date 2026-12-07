import json,numpy as np
from pathlib import Path
from collections import defaultdict
o=Path(__file__).parent
out={}
for ds in ['nyuv2','tum']:
 a=defaultdict(lambda:np.zeros(5))
 for p in (Path('Proj/outputs/explore_b/video_fusion')/ds/'seed_2026/held_out').glob('*/batches/*.json'):
  for row in json.loads(p.read_text()):
   s=row['scores'];a[row['group']]+=np.array([s['raw'][4]]+[s[k][3] for k in ['raw','raw/unet_guided','raw/residual_guided_unet','farneback_rule']])
 x=np.stack(list(a.values()));draw=np.random.default_rng(2026).integers(len(x),size=(5000,len(x)));b=x[draw].sum(1)
 print(ds,len(x),x.sum(0)[1:]/x.sum(0)[0])
 out[ds]={}
 for i in range(2,5):
  ci=np.quantile((b[:,i]-b[:,1])/b[:,0],[.025,.975]);w=int((x[:,i]<x[:,1]).sum());print(i,ci,w);out[ds][i]=[ci.tolist(),w]
json.dump(out,open(o/'temporal_ci.json','w'))
