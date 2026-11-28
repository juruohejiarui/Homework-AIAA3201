import json,math
from pathlib import Path
import torch,numpy as np,pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path('Proj/outputs/explore_b/video_calibration_low_capacity/tum/seed_2026');out=Path('/tmp/tum_global_audit_20261126');anchor=.8889943361282349;refit=.8863504563423585;grid=anchor*np.exp(np.linspace(-math.log(1.1),math.log(1.1),193));raws={'dev':.45057974853279653,'test':.242789099522779}
fig,axes=plt.subplots(1,3,figsize=(13.5,4),layout='constrained')
for ax,split in zip(axes,['train','dev','test']):
 blocks=[torch.load(p,map_location='cpu',weights_only=True) for p in sorted((root/'tables'/split).glob('*.pt'))];cost=torch.cat([b['costs'] for b in blocks]).numpy();valid=torch.cat([b['valid'] for b in blocks]).numpy();y=cost[valid].mean(0,dtype=np.float64);best=y.argmin();ax.plot(grid,y,color='#2277aa',label='Frame-mean AbsRel');ax.axvline(anchor,c='#d66b20',label='Frozen anchor');ax.axvline(refit,c='#7b3f9b',ls='--',label='Frozen refit');ax.scatter(grid[best],y[best],c='#23924a',s=35,zorder=4,label='GT curve minimum (diagnostic)');ax.annotate(f'{grid[best]:.4f}',(grid[best],y[best]),xytext=(5,7),textcoords='offset points',fontsize=9)
 if split in raws:ax.scatter([1.],[raws[split]],marker='x',s=45,c='black',label='Raw')
 ax.set(title=f'TUM {split}: {int(valid.sum()):,} valid frames',xlabel='Global multiplier s',ylabel='AbsRel',xlim=(.8,1.015));ax.grid(alpha=.2)
axes[0].legend(fontsize=7);fig.savefig(out/'loss_curves.png',dpi=170);plt.close(fig)
df=pd.read_csv(out/'recording_results.csv').sort_values('anchor_delta');labels=df.group.str.replace('rgbd_dataset_','',regex=False).str.replace('_validation','',regex=False);y=np.arange(len(df));fig,axes=plt.subplots(1,2,figsize=(14,11),sharey=True,layout='constrained');a=axes[0];a.barh(y,df.anchor_delta,color=np.where(df.anchor_delta<0,'#2277aa','#d66b20'),alpha=.8,label='Anchor minus Raw');a.scatter(df.refit_delta,y,marker='x',c='black',s=17,label='Refit minus Raw');a.set(yticks=y,yticklabels=labels,xlabel='Delta AbsRel (negative = improvement)',title='11 recordings improve; 22 deteriorate');a.invert_yaxis();a.tick_params(axis='y',labelsize=7);a.legend(fontsize=8)
b=axes[1];b.barh(y,100*(df.anchor_delta1-df.raw_delta1),color=np.where(df.anchor_delta1>=df.raw_delta1,'#2277aa','#d66b20'));b.set(xlabel='Delta delta1 (percentage points; positive = improvement)',title='Mean AbsRel gains need not improve delta1')
for a in axes:a.axvline(0,c='black',lw=.7);a.grid(axis='x',alpha=.2)
fig.savefig(out/'recording_effects.png',dpi=160);plt.close(fig)
print('Scientific charts generated.')
