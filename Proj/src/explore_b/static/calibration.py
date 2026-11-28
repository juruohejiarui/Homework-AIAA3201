"""One configuration and train/eval/audit entry point for all scale calibrators."""
import argparse
import fcntl
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch

from depth_project.io import file_hash, read_json, write_json
from depth_project.paths import PROJECT
from explore_b.static.adaptive_data import cache_inputs, dataset_spec
from explore_b.static.adaptive_eval import evaluate as adaptive_evaluate, summarize
from explore_b.static.adaptive_models import ScaleGate, fit_direct
from explore_b.static.adaptive_train import fit_pairs, read_examples, train_joint
from explore_b.static.calibration_store import CONFIG, freeze, merge_maps, refresh, save_evaluation, verify
from explore_b.static.routing_eval import (assignment_audit, audit_ci, average_scales, estimate_latent,
    fixed_grid, infer_heads, margins, materialize_actions, oracle_stats, ridge_costs, score_grid,
    evaluate as router_evaluate)
from explore_b.static.routing_train import prepare_models, train as router_train


def update_records(root, file, phase, values):
    path=root/file
    old=read_json(path) if path.exists() else {}
    old.update({f'{phase}/{k}':v for k,v in values.items()})
    write_json(path,old)


def ridge_heads(cfg, train_labels, dev):
    from explore_b.static.scale_routing import fit_ridge, predict
    models = {}
    for label, channels in (("stats", 25), ("pooled", train_labels.x.shape[1])):
        for alpha in cfg["ridge_penalties"]:
            model = fit_ridge(train_labels.x[:, :channels],
                              train_labels.cost-train_labels.cost[:, :1], alpha)
            estimates = predict(model, dev.x[:, :channels])
            for kind, indices in (("bi", [0, 2]), ("multi", [0, 1, 2, 3])):
                action = np.asarray(indices)[estimates[:, indices].argmin(1)]
                error = float(dev.cost[np.arange(len(action)), action].mean())
                key = f"ridge_{kind}"
                if key not in models or error < models[key]["validation_abs_rel"]:
                    models[key] = {"model": model, "channels": channels, "choices": indices,
                                   "penalty": alpha, "features": label, "validation_abs_rel": error}
    return models


def load_models(root, phase, state, cfg, device):
    models=({name:ScaleGate(name.rsplit('_',1)[0],state['bank']).to(device)
             for name in state['checkpoint_sha256']} if phase=='adaptive'
            else prepare_models(state['bank'],cfg['seeds'],device))
    for name,model in models.items():
        path=root/'models'/phase/'checkpoints'/f'{name}.pt'
        model.load_state_dict(torch.load(path,map_location='cpu',weights_only=True))
        model.eval()
    return models


def fit_adaptive(cfg,root,rows,device,limit):
    model_root=root/'models/adaptive'
    model_root.mkdir(parents=True,exist_ok=True)
    direct=fit_direct(fit_pairs(root,rows['train']))
    write_json(root/'direct_fit.json',direct)
    train=read_examples(root,'train',rows['train'],cfg['train_pixels'])
    dev=read_examples(root,'dev',rows['dev'])
    models,best,history=train_joint(cfg,model_root,train,dev,direct['bank'],limit,device)
    del train,dev
    update_records(root,'history.json','adaptive',history)
    candidates={f'direct_{k}':v for k,v in direct['direct'].items()}
    with TemporaryDirectory(prefix='calibration-adaptive-dev-') as tmp:
        output=adaptive_evaluate(Path(tmp),'dev',rows['dev'],candidates,models,direct['bank'],
                                root.name,device,cfg['batch_size'],cache_root=root)
    reference=min(candidates,key=lambda k:sum(r['abs_rel'] for r in output[k]))
    metrics,_=summarize(output,reference,cfg['bootstrap_reps'])
    save_evaluation(root,'adaptive','dev',output,metrics)
    return {'bank':direct['bank'],'best':best,'direct_reference':reference,
            'checkpoint_sha256':{n:file_hash(model_root/'checkpoints'/f'{n}.pt') for n in models}}


def fit_router(cfg,root,rows,device,limit):
    from explore_b.static.routing_data import load_labels
    direct=read_json(root/'direct_fit.json')['direct']
    bank=[1.,direct['median'],direct['weighted_median'],read_json(root/'direct_fit.json')['bank'][2]]
    model_root=root/'models/router'
    model_root.mkdir(parents=True,exist_ok=True)
    train_labels=load_labels(root,root.name,'train',rows['train'],bank,limit,cfg['train_pixels'])
    dev_labels=load_labels(root,root.name,'dev',rows['dev'],bank,limit,None)
    ridge=ridge_heads(cfg,train_labels,dev_labels)
    models,history=router_train(cfg,cfg,model_root,train_labels,dev_labels,bank,root.name,limit,device)
    update_records(root,'history.json','router',history)
    best={n:min(values,key=lambda v:v['abs_rel']) for n,values in history.items()}
    del train_labels,dev_labels
    scales,scores,stats=infer_heads(root,'dev',rows['dev'],models,device,cfg['batch_size'],cfg['cost_unit'])
    scores.update(ridge_costs(ridge,stats))
    grid=fixed_grid(direct,bank)
    errors=score_grid(root,'dev',rows['dev'],grid,limit)
    best_fixed=float(grid[errors.mean(0).argmin()])
    candidate_errors=errors[:,np.searchsorted(grid,bank)]
    # Both datasets fit the same frozen-feature heads as part of the main experiment.
    latent,descriptors=estimate_latent(cfg,cfg,root.name,root,root,rows,stats,candidate_errors,bank,limit)
    scores.update(ridge_costs(latent,descriptors))
    policies,scans=margins(scores,candidate_errors,cfg['risk_margins'])
    actions=materialize_actions(scales,scores,policies,bank)
    means=average_scales(root,rows['dev'],'dev',root.name,scales)
    matched={k:float(v.mean()) for k,v in means.items()}
    with TemporaryDirectory(prefix='calibration-router-dev-') as tmp:
        metrics,action_rows,output=router_evaluate(root,Path(tmp),root.name,'dev',rows['dev'],scales,
                                      matched,best_fixed,bank,actions,limit,cfg['bootstrap_reps'])
    save_evaluation(root,'router','dev',output,metrics,action_rows)
    write_json(root/'validation_policy.json',{'margin_scan':scans,'fixed_sweep':{
        'scales':grid.tolist(),'abs_rel':errors.mean(0).tolist()},
        'oracle':oracle_stats(scales,action_rows,output,scores)})
    return {'bank':bank,'best':best,'ridge':ridge,'latent':latent,'margins':policies,'matched':matched,
            'best_fixed':best_fixed,'checkpoint_sha256':{n:file_hash(model_root/'checkpoints'/f'{n}.pt') for n in models}}


def train(cfg,root,rows):
    if (root/'frozen.json').exists():
        verify(cfg,root)
        print(f'{root.name}: all calibration heads already frozen',flush=True)
        return
    for split in ('train','dev'):
        cache_inputs(cfg,root.name,split,rows[split],root)
    device=torch.device('cuda')
    limit=10 if root.name=='nyu' else 80
    adaptive=fit_adaptive(cfg,root,rows,device,limit)
    router=fit_router(cfg,root,rows,device,limit)
    freeze(cfg,root,{'adaptive':adaptive,'router':router})


def evaluate(cfg,root,rows,recompute=False):
    frozen=verify(cfg,root)
    if (root/'test.json').exists() and not recompute:
        if read_json(root/'test.json')['frozen_sha256']!=file_hash(root/'frozen.json'):
            raise ValueError('Test result belongs to another freeze')
        print(f'{root.name}: existing test result verified',flush=True)
        return
    cache_inputs(cfg,root.name,'test',rows['test'],root)
    limit=10 if root.name=='nyu' else 80
    device=torch.device('cuda')
    for phase,state in frozen['phases'].items():
        models=load_models(root,phase,state,cfg,device)
        with TemporaryDirectory(prefix=f'calibration-{phase}-test-') as tmp:
            tmp=Path(tmp)
            if phase=='adaptive':
                fit=read_json(root/'direct_fit.json')
                direct={f'direct_{k}':v for k,v in fit['direct'].items()}
                output=adaptive_evaluate(tmp,'test',rows['test'],direct,models,state['bank'],root.name,
                                         device,cfg['batch_size'],cache_root=root)
                metrics,_=summarize(output,state['direct_reference'],cfg['bootstrap_reps'])
                save_evaluation(root,phase,'test',output,metrics)
                merge_maps(root,phase,tmp/'scale_maps/test')
            else:
                scales,scores,stats=infer_heads(root,'test',rows['test'],models,device,cfg['batch_size'],cfg['cost_unit'])
                scores.update(ridge_costs(state['ridge'],stats))
                from explore_b.static.routing_features import latent_features
                features=latent_features(cfg,root.name,root,'test',rows['test'])
                scores.update(ridge_costs(state['latent'],np.column_stack((stats,features))))
                actions=materialize_actions(scales,scores,state['margins'],state['bank'])
                # The frozen registry declares outputs; margin variants are not invented at test time.
                for name in set(scales)-set(state['matched']):
                    scales.pop(name)
                    actions.pop(name,None)
                metrics,action_rows,output=router_evaluate(root,tmp,root.name,'test',rows['test'],scales,
                    state['matched'],state['best_fixed'],state['bank'],actions,limit,cfg['bootstrap_reps'])
                save_evaluation(root,phase,'test',output,metrics,action_rows)
                means=average_scales(root,rows['test'],'test',root.name,scales)
                proposals={f'{k}_image_mean' if scales[k].ndim>1 else k:v for k,v in means.items()}
                refs={k:state['matched'][k.removesuffix('_image_mean')] for k in proposals}
                audit=assignment_audit(root,'test',rows['test'],proposals,refs,limit,cfg,cfg['bootstrap_reps'])
                write_json(root/'assignment.json',{f'{phase}/{k}':audit_ci(v,cfg['bootstrap_reps']) for k,v in audit.items()})
                from explore_b.static.adaptive_eval import paired_ci,resampling
                groups=resampling(output['raw'],cfg['bootstrap_reps'])
                write_json(root/'spatial_vs_image_mean.json',{
                    f'{phase}/{k}':paired_ci(output[k],output[f'{k}_image_mean'],output['raw'],groups)
                    for k,v in scales.items() if v.ndim>1})
                update_records(root,'oracles.json','test',{'router':oracle_stats(scales,action_rows,output,scores)})
                merge_maps(root,phase,tmp/'scale_maps')
        del models


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=CONFIG)
    parser.add_argument('--dataset',choices=('nyu','kitti','all'),default='all')
    parser.add_argument('--stage',choices=('train','eval','run','verify','audit','report'),default='verify')
    parser.add_argument('--recompute',action='store_true')
    args=parser.parse_args()
    if args.stage in ('audit','report') and args.dataset!='all':
        parser.error('The complete audit/report requires --dataset all')
    cfg=read_json(args.config)
    datasets=('nyu','kitti') if args.dataset=='all' else (args.dataset,)
    for ds in datasets:
        root=PROJECT/cfg['output']/ds
        root.mkdir(parents=True,exist_ok=True)
        _,rows=dataset_spec(cfg,ds)
        with (root/'run.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            if args.stage in ('train','run'):
                train(cfg,root,rows)
            if args.stage in ('eval','run'):
                evaluate(cfg,root,rows,args.recompute)
            if (root/'frozen.json').exists():
                verify(cfg,root)
    if args.stage!='train':
        merged=refresh(cfg,datasets)
        if args.stage in ('audit','report'):
            from explore_b.static.calibration_scene_audit import run
            run(cfg,merged)


if __name__=='__main__':
    main()
