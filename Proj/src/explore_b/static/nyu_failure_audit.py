"""NYU-only material, sensor-support and calibration failure audit; no model execution."""
import csv
import json
from pathlib import Path

import cv2
import h5py
import numpy as np
from PIL import Image, ImageDraw

from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT
from explore_b.static.calibration_store import CONFIG, verify

# Image coordinates are half-open [x0,y0,x1,y1], on the native 640x480 RGB canvas.
ROIS = {
    '35': {'glass_interior': [425,175,525,260], 'door_frame': [390,165,407,260]},
    '1206': {'glass_table': [135,300,240,326], 'window': [405,55,510,160]},
    '731': {'mirror_center': [180,80,350,210]},
    '47': {'mirror_center': [380,130,465,210]},
    '686': {'shower_glass': [240,100,285,220], 'adjacent_tile': [170,100,205,220]},
    '14': {'window': [410,85,520,210]},
}
MATERIAL_IDS = ['35','1206','731','47','686','14','335','555','580','311','772','168','194','1412']
SEMANTICS = {'window': [59], 'mirror': [122], 'glass_pane': [412],
             'glass_objects': [293,304,316,612,622,636,705,721,889]}


def dump_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, keys)
        writer.writeheader()
        writer.writerows(rows)


def mean_or_none(a):
    return float(np.mean(a)) if len(a) else None


def measurements(mask, gt, sensor, predictions):
    present = mask & np.isfinite(sensor) & (sensor > .001) & (sensor < 10)
    missing = mask & ~present
    result = {'pixels': int(mask.sum()), 'sensor_valid_fraction': float(present.sum()/mask.sum()),
              'gt_median_m': float(np.median(gt[mask])),
              'sensor_median_m': float(np.median(sensor[present])) if present.any() else None,
              'filled_gt_on_sensor_median_m': float(np.median(gt[present])) if present.any() else None,
              'filled_vs_sensor_absdiff_m': mean_or_none(np.abs(gt[present]-sensor[present]))}
    for name, pred in predictions.items():
        p = np.clip(pred, .001, 10)
        result[name] = {'pred_median_m': float(np.median(pred[mask])),
            'abs_rel_filled': float(np.mean(np.abs(p[mask]-gt[mask])/gt[mask])),
            'under_fraction': float(np.mean(pred[mask]<gt[mask])),
            'abs_rel_filled_sensor_supported': mean_or_none(np.abs(p[present]-gt[present])/gt[present]),
            'abs_rel_sensor': mean_or_none(np.abs(p[present]-sensor[present])/sensor[present]),
            'abs_rel_filled_missing': mean_or_none(np.abs(p[missing]-gt[missing])/gt[missing])}
    return result


def calibration_predictions(root, image_id, depth, data):
    predictions = {'raw': depth.astype(np.float64)}
    for short, name in [('fixed','router/fixed_best'),('latent_bi','router/latent_bi'),
                         ('latent_multi','router/latent_multi'),('latent_margin','router/latent_multi_margin')]:
        predictions[short] = depth.astype(np.float64)*data[name][image_id]['scale']
    with np.load(root/'scale_maps'/f'{image_id}.npz', allow_pickle=False) as maps:
        fields = [cv2.resize(maps[f'router/unet_soft_{seed}'], (640,480),
                             interpolation=cv2.INTER_LINEAR) for seed in (2026,42,114)]
    predictions['spatial'] = depth.astype(np.float64)*np.mean(fields, axis=0, dtype=np.float64)
    return predictions


def image_panel(rgb, gt, sensor, pred, valid, image_id, group, metrics, path):
    from matplotlib import colormaps
    def paint(value, mask, limit, palette):
        scaled = np.nan_to_num(np.clip(value/limit,0,1))
        out = (colormaps[palette](scaled)[...,:3]*255).astype(np.uint8)
        out[~mask] = (25,25,25)
        return out
    signed = np.clip((pred['raw']-gt)/2, -1, 1)
    div = (colormaps['coolwarm']((signed+1)/2)[...,:3]*255).astype(np.uint8)
    div[~valid] = 25
    rgb = rgb.copy()
    cv2.rectangle(rgb,(41,45),(600,470),(255,200,0),2)
    for label,(x0,y0,x1,y1) in ROIS.get(image_id,{}).items():
        cv2.rectangle(rgb,(x0,y0),(x1-1,y1-1),(255,40,255),2)
        cv2.putText(rgb,label,(x0,max(y0-4,12)),cv2.FONT_HERSHEY_SIMPLEX,.38,(255,40,255),1)
    panels = [(rgb,'RGB: yellow=scoring crop; magenta=ROI'),
        (paint(gt,valid,10,'turbo'),'GT depths (inpainted), 0..10 m'),
        (paint(sensor,valid & np.isfinite(sensor) & (sensor>.001) & (sensor<10),10,'turbo'),
         'rawDepths sensor; dark=no valid sample'),
        (paint(pred['raw'],valid,10,'turbo'),'Raw UniDepthV2, 0..10 m')]
    for key,title in [('fixed','Fixed best'),('latent_bi','Latent Bi'),
                       ('latent_margin','Latent Multi+margin'),('spatial','U-Net Soft ensemble')]:
        panels.append((paint(pred[key],valid,10,'turbo'),title+', 0..10 m'))
    panels.append((div,'Raw-GT: blue=near, red=far; +/-2 m'))
    for key,title in [('raw','Raw'),('latent_margin','Latent Multi+margin'),('spatial','U-Net Soft ensemble')]:
        panels.append((paint(np.abs(np.clip(pred[key],.001,10)-gt)/gt,valid,1,'magma'),title+' pixel AbsRel: 0..1'))
    canvas = Image.new('RGB',(1280,880),'white');draw = ImageDraw.Draw(canvas)
    draw.text((8,5),f'NYU #{image_id} {group}',fill='black')
    for i,(array,label) in enumerate(panels):
        x=(i%4)*320;y=27+(i//4)*263
        draw.text((x+4,y),label,fill='black')
        canvas.paste(Image.fromarray(array).resize((320,240)),(x,y+18))
    desc=' | '.join(f'{key}={metrics[key]:.4f}' for key in ['raw','fixed','latent_bi','latent_margin','spatial'])
    draw.text((8,822),'Full-image AbsRel: '+desc,fill='black')
    for j,(palette,label) in enumerate([('turbo','Depth: 0     2     4     6     8     10 m'),
                                       ('magma','AbsRel: 0    .2    .4    .6    .8    >=1')]):
        ramp=np.tile(np.linspace(0,1,280),(12,1));a=(colormaps[palette](ramp)[...,:3]*255).astype(np.uint8)
        canvas.paste(Image.fromarray(a),(10+j*440,846));draw.text((10+j*440,861),label,fill='black')
    canvas.save(path)


def run():
    cfg=read_json(CONFIG);root=PROJECT/cfg['output']/'nyu';verify(cfg,root)
    out=root/'failure_audit';out.mkdir(exist_ok=True)
    original_path=root/'test_per_image.json';ensemble=PROJECT/'outputs/explore_b/scale_calibration_ensemble/nyu'
    source_hash=file_hash(original_path);frozen_hash=file_hash(root/'frozen.json')
    identity=read_json(ensemble/'identity.json');result=read_json(ensemble/'test.json')
    if (identity['source_frozen_sha256']!=frozen_hash
            or identity['test_per_image_sha256']!=source_hash
            or result['identity_sha256']!=file_hash(ensemble/'identity.json')
            or result['test_per_image_sha256']!=file_hash(ensemble/'test_per_image.json')):
        raise ValueError('Ensemble provenance differs from the canonical NYU results')
    datasets=read_json(original_path);datasets.update(read_json(ensemble/'test_per_image.json'))
    identifiers=[r['id'] for r in datasets['router/raw']]
    for name,rows in datasets.items():
        if [r['id'] for r in rows]!=identifiers:raise ValueError(f'ID mismatch: {name}')
    data={k:{r['id']:r for r in v} for k,v in datasets.items()}
    raw=np.array([r['abs_rel'] for r in datasets['router/raw']]);fixed=np.array([r['abs_rel'] for r in datasets['router/fixed_best']])
    groups=[r['group'] for r in datasets['router/raw']];high=raw>=np.quantile(raw,.9)
    selected={};selections=[]
    def pick(method,category,mask,priority,limit=2):
        candidates=np.flatnonzero(mask);chosen=[]
        if not len(candidates):return
        order=candidates[np.argsort(-priority[candidates],kind='stable')]
        first=int(order[0]);chosen.append(first)
        if len(candidates)<=3:
            chosen=[int(i) for i in order]
        elif limit>1:
            pool=[int(i) for i in candidates if groups[i]!=groups[first]]
            if not pool:pool=[int(i) for i in candidates if i!=first]
            if pool:
                median=float(np.median(priority[candidates]));chosen.append(min(pool,key=lambda i:abs(priority[i]-median)))
        for i in chosen:
            id=identifiers[i];record={'id':id,'group':groups[i],'method':method,'category':category,
                 'selection':('all_rare_cases' if len(candidates)<=3 else
                              'largest_contrast' if i==first else 'near_median_different_scene'),
                 'population':int(mask.sum()),'raw_abs_rel':float(raw[i]),'fixed_abs_rel':float(fixed[i]),
                 'model_abs_rel':float(np.array([r['abs_rel'] for r in datasets[method]])[i])}
            selections.append(record);selected.setdefault(id,[]).append(category+':'+method)
    transitions=[]
    for name,rows in datasets.items():
        a=np.array([r['abs_rel'] for r in rows]);delta=a-raw;before=fixed>raw
        masks={'rescued_to_raw':before & (a==raw),'rescued_strict':before & (a<raw),
          'still_worse_reduced':before & (a>raw) & (a<fixed),
          'still_worse_equal_fixed':before & (a>raw) & (a==fixed),
          'still_worse_amplified':before & (a>raw) & (a>fixed),
          'introduced':~before & (a>raw),'kept_improved_strict':~before & (a<raw),
          'kept_neutral':~before & (a==raw)}
        assert np.stack(list(masks.values())).sum(axis=0).tolist()==[1]*len(raw)
        transitions.append({'method':name,**{k:int(v.sum()) for k,v in masks.items()},
           'raw_high_count':int(high.sum()),'raw_high_improved':int((high&(a<raw)).sum()),
           'raw_high_equal':int((high&(a==raw)).sum()),'raw_high_worsened':int((high&(a>raw)).sum()),
           'raw_high_abs_rel':float(a[high].mean()),'raw_high_mean_delta':float(delta[high].mean()),
           'worse_count':int((a>raw).sum()),'worse_005_count':int((delta>.005).sum())})
        if name in ['router/latent_bi','router/latent_multi_margin','router/unet_soft_ensemble']:
            for category,mask in masks.items():pick(name,category,mask,np.abs(a-fixed))
            pick(name,'raw_high_still_worse',high&(a>raw),delta)
            pick(name,'raw_high_improved_but_high_residual',high&(a<raw),a)
            pick(name,'initially_good_calibrated_worse',(raw<=np.quantile(raw,.25))&(a>raw),delta)
        if name=='router/latent_multi_margin':
            for i in np.flatnonzero(masks['introduced']):selected.setdefault(identifiers[i],[]).append('all_latent_new_harm')
    # Include the eight highest original errors, with no material prefilter.
    for i in np.argsort(-raw)[:8]:selected.setdefault(identifiers[i],[]).append('top8_raw_error')
    for id in MATERIAL_IDS:selected.setdefault(id,[]).append('visually_reviewed_material')
    metadata=[];semantics=[];rois=[];cases=[]
    mat=PROJECT/cfg['datasets']['nyu']['mat']
    with h5py.File(mat) as source:
        for i,id in enumerate(identifiers):
            ii=int(id)-1;gt=source['depths'][ii].T.astype(np.float64);sensor=source['rawDepths'][ii].T.astype(np.float64);labels=source['labels'][ii].T
            with np.load(root/'cache/test'/f'{id}.npz',allow_pickle=False) as cached:
                depth=cached['depth'];index=cached['index'];valid=np.zeros(gt.shape,bool);valid.ravel()[index]=True
                assert np.array_equal(cached['gt'].astype(np.float64),gt.ravel()[index])
            sensed=valid&np.isfinite(sensor)&(sensor>.001)&(sensor<10)
            scalar=measurements(valid,gt,sensor,{'raw':depth})
            metadata.append({'id':id,'group':groups[i],'raw_abs_rel':float(raw[i]),'raw_high':bool(high[i]),
                  'raw_median_ratio':float(np.median(depth[valid]/gt[valid])),**scalar})
            assert np.isclose(scalar['raw']['abs_rel_filled'],raw[i],atol=1e-12,rtol=0)
            for label,indices in SEMANTICS.items():
                mask=valid&np.isin(labels,indices)
                if mask.sum()>=300:
                    semantics.append({'id':id,'group':groups[i],'semantic_class':label,
                        **measurements(mask,gt,sensor,{'raw':depth}),
                        'absrel_error_mass_share':float((np.abs(np.clip(depth[mask],.001,10)-gt[mask])/gt[mask]).sum()/(raw[i]*valid.sum()))})
            if id in selected:
                pred=calibration_predictions(root,id,depth,data)
                checks={'raw':'router/raw','fixed':'router/fixed_best','latent_bi':'router/latent_bi',
                        'latent_multi':'router/latent_multi','latent_margin':'router/latent_multi_margin',
                        'spatial':'router/unet_soft_ensemble'}
                scores={}
                for short,key in checks.items():
                    score=float(np.mean(np.abs(np.clip(pred[short][valid],.001,10)-gt[valid])/gt[valid]));scores[short]=score
                    assert np.isclose(score,data[key][id]['abs_rel'],atol=3e-7,rtol=0),(id,key,score,data[key][id]['abs_rel'])
                case={'id':id,'group':groups[i],'reasons':selected[id],
                    'scores':scores,'scales':{short:data[key][id]['scale'] for short,key in checks.items()},
                    'sensor_valid_fraction':float(sensed.sum()/valid.sum()),
                    'gt_median_m':float(np.median(gt[valid])),
                    'raw_median_ratio':float(np.median(depth[valid]/gt[valid])),
                    'semantic_classes':[s['semantic_class'] for s in semantics if s['id']==id]}
                cases.append(case)
                for label,(x0,y0,x1,y1) in ROIS.get(id,{}).items():
                    mask=np.zeros(gt.shape,bool);mask[y0:y1,x0:x1]=True;mask &=valid
                    assert mask.sum()>0
                    rois.append({'id':id,'roi':label,'box_xyxy':[x0,y0,x1,y1],
                                 **measurements(mask,gt,sensor,pred)})
                rgb=source['images'][ii].transpose(2,1,0)
                image_panel(rgb,gt,sensor,pred,valid,id,groups[i],scores,out/f'case_{id}.png')
            if (i+1)%100==0:print(f'NYU audit {i+1}/{len(raw)}',flush=True)
    write_json(out/'transitions.json',transitions);dump_csv(out/'transitions.csv',transitions)
    write_json(out/'image_sensor_metadata.json',metadata)
    write_json(out/'semantic_regions.json',semantics);write_json(out/'roi_measurements.json',rois)
    write_json(out/'sample_selection.json',selections);write_json(out/'cases.json',cases)
    summary={'dataset':'nyu','count':len(raw),'raw_high_threshold':float(np.quantile(raw,.9)),
        'raw_high_count':int(high.sum()),'selected_images':len(cases),'selection_records':len(selections),
        'semantic_min_pixels':300,'semantics':{},'all_pixels':{},'top8_raw_ids':[identifiers[i] for i in np.argsort(-raw)[:8]]}
    for key in ['all','high','other']:
        mm=metadata if key=='all' else [r for r in metadata if r['raw_high']==(key=='high')]
        summary['all_pixels'][key]={'images':len(mm),'image_mean_raw_abs_rel':float(np.mean([r['raw_abs_rel'] for r in mm])),
            'image_mean_sensor_valid_fraction':float(np.mean([r['sensor_valid_fraction'] for r in mm])),
            'image_mean_absrel_sensor_supported':float(np.mean([r['raw']['abs_rel_filled_sensor_supported'] for r in mm])),
            'image_mean_absrel_filled_missing':float(np.mean([r['raw']['abs_rel_filled_missing'] for r in mm]))}
    for key in SEMANTICS:
        rr=[r for r in semantics if r['semantic_class']==key]
        summary['semantics'][key]={'images':len(rr),'high_error_images':sum(r['raw_abs_rel']>=summary['raw_high_threshold'] for r in metadata if r['id'] in {x['id'] for x in rr}),
            'image_mean_sensor_valid_fraction':float(np.mean([r['sensor_valid_fraction'] for r in rr])) if rr else None,
            'image_mean_roi_absrel':float(np.mean([r['raw']['abs_rel_filled'] for r in rr])) if rr else None,
            'image_mean_roi_under_fraction':float(np.mean([r['raw']['under_fraction'] for r in rr])) if rr else None,
            'image_mean_error_mass_share':float(np.mean([r['absrel_error_mass_share'] for r in rr])) if rr else None}
    write_json(out/'summary.json',summary)
    inputs=[CONFIG,root/'frozen.json',root/'test.json',original_path,ensemble/'identity.json',ensemble/'test.json',
            ensemble/'test_per_image.json',mat,Path(__file__),Path(__file__).with_name('nyu_failure_audit_report.py')]
    write_json(out/'identity.json',{'dataset':'nyu','scope':'held-out only; no training or metric changes',
        'input_sha256':{str(p):file_hash(p) for p in inputs},'roi_boxes':ROIS,
        'sensor_support':'rawDepths finite and .001 < depth < 10; additional diagnostic, not new benchmark mask',
        'high_error_definition':'top decile of original per-image AbsRel, before any model inspection',
        'transition_reference':'router/fixed_best; worse means model AbsRel > same Raw, strict comparison',
        'visual_review':'RGB, filled GT, sensor GT, raw/corrected depth, signed and relative errors; semantic labels are candidates, not verified material masks'})
    assert file_hash(original_path)==source_hash and file_hash(root/'frozen.json')==frozen_hash
    from explore_b.static.nyu_failure_audit_report import write_report
    write_report(out)
    print(json.dumps(summary,indent=2),flush=True)
    print('Audit data:',out,flush=True)


if __name__=='__main__':run()
