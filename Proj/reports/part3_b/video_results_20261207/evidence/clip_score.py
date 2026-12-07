import numpy as np,cv2,json,subprocess
from pathlib import Path
from depth_project.baselines.temporal import grid,sample
o=Path('outputs/explore_b/clip_20261207')
o.mkdir(parents=True, exist_ok=True)
r=Path('outputs/baselines/rollercoaster_20261119')
rgb=np.load(r/'video/frames.npz')['frames']
flow=np.load(r/'rgb_flow.npz'); f,b=flow['forward'],flow['backward']
m=np.load(r/'masks.npz'); v,t=m['forward_valid'],m['trajectory_valid']
g=grid(v.shape[1:])
edges=np.stack([cv2.dilate(cv2.Canny(cv2.cvtColor(x,cv2.COLOR_RGB2GRAY),80,160),np.ones((5,5),np.uint8))>0 for x in rgb])
data=np.load(o/'depth.npz')
a={};s={};z={};maps={}
for k in data.files:
 d=data[k];assert np.isfinite(d).all() and d.min()>0
 y=1/d;lo,hi=np.percentile(y,[5,95]);span=hi-lo
 if k=='raw':base=span;origin=lo
 x=((y-lo)/span).astype('f');z[k]=((y-origin)/base).astype('f')
 e=np.stack([abs(sample(x[i+1],g+f[i])-x[i]) for i in range(69)])
 maps[k]=np.where(v,e*span/base,np.nan)
 p=np.array([w[h].mean() for w,h in zip(e,v)])
 tr=np.concatenate([abs(sample(x[i-1],g+b[i-1])-2*x[i]+sample(x[i+1],g+f[i]))[t[i-1]] for i in range(1,69)])
 a[k]=p
 stats=np.loadtxt(o/'controls.txt',dtype=str);c=stats[stats[:,1]==k,2:].astype(float)
 s[k]=dict(mean=p.mean(),p95=np.percentile(p,95),triple=np.percentile(tr,95),common=p.mean()*span/base,edge=e[v&edges[:-1]].mean()*span/base,flat=e[v&~edges[:-1]].mean()*span/base,wins=(p<a['raw']).sum(),commonwins=(p*span/base<a['raw']).sum(),controls=c.mean(0).tolist() if len(c) else [],span=span,peak=p.argmax(),skipfirst=p[1:].mean(),pairs=p.tolist())
 print(k,{j:round(float(u),6) if np.isscalar(u) else u for j,u in s[k].items() if j!='pairs'},flush=True)
json.dump(s,open(o/'scores.json','w'),default=float)
for k in data.files:
 y=-np.log(data[k]);
 if k=="raw": low,high=np.percentile(y,[.1,99.9]);print("raw depth",np.median(data[k],axis=(1,2))[[0,30,60,62,63,64,65,66,67,68,69]])
 z[k]=(y-low)/(high-low)
 p=np.array([abs(sample(y[i+1],g+f[i])-y[i])[v[i]].mean() for i in range(69)]);print(k,"log",p.mean(),np.median(p),p[1:60].mean(),p[60:].mean())
def color(x):return cv2.applyColorMap(np.clip(np.nan_to_num(x)*200+20,0,255).astype('uint8'),cv2.COLORMAP_INFERNO)
def tile(y,k):
 y=y.copy();cv2.putText(y,k,(6,22),0,.65,(255,255,255),2);return y
def frame(i):
 arr=[tile(rgb[i,:,:,::-1],f'RGB {i}')]+[tile(color(z[k][i]),k) for k in z]
 return np.vstack([np.hstack(arr[:3]),np.hstack(arr[3:])])
proc=subprocess.Popen('ffmpeg -loglevel error -y -f rawvideo -pix_fmt bgr24 -s 1920x720 -r 24 -i - -c:v libx264 -threads 3 -crf 16 -pix_fmt yuv420p compare.mp4'.replace('compare.mp4',str(o/'compare.mp4')).split(),stdin=subprocess.PIPE)
for i in range(70):proc.stdin.write(frame(i).tobytes())
proc.stdin.close();assert proc.wait()==0
delta=np.mean([np.nanmean(maps[k]-maps['raw'],axis=(1,2)) for k in list(z)[1:]],0)
idx=[0,int(delta.argmin()),int(delta.argmax()),66,68];print(idx)
for i in idx:
 arr=[rgb[i,:,:,::-1]]+[color(z[k][i]) for k in z]
 err=[rgb[i+1,:,:,::-1]]+[np.where(v[i,:,:,None],color(np.sqrt(maps[k][i])),255).astype('uint8') for k in z]
 cv2.imwrite(str(o/f'{i}.png'),cv2.resize(np.vstack([np.hstack(arr),np.hstack([rgb[i+1,:,:,::-1]]+[color(z[k][i+1]) for k in z]),np.hstack(err)]),(1800,507),interpolation=cv2.INTER_AREA))
 print(i,[round(float(np.nanmean(maps[k][i])),5) for k in z])
