"""Frozen Dataset V2 evaluation of all 60 multi-seed checkpoints. No training."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from train import MODEL_REGISTRY
from ablation_study import select_columns
from ergolift.training.multi_seed_experiment import MODELS, SEEDS

from ergolift.paths import ROOT
CLASSES=['squat','semi_squat','stoop']

def metrics(y,p,prob):
    pr,re,f1,_=precision_recall_fscore_support(y,p,labels=[0,1,2],average='macro',zero_division=0)
    return dict(n=len(y),accuracy=accuracy_score(y,p),precision=pr,recall=re,macro_f1=f1,loss=float(-np.log(np.clip(prob[np.arange(len(y)),y],1e-30,1)).mean()))

def sync(device):
    if device.type=='cuda': torch.cuda.synchronize(device)

def benchmark(model,x,device,repeats):
    model=model.to(device).eval(); sample=x[:1].to(device)
    with torch.inference_mode():
        for _ in range(10): model(sample)
        sync(device); times=[]
        for _ in range(repeats):
            sync(device); t=time.perf_counter(); model(sample); sync(device); times.append((time.perf_counter()-t)*1000)
    return float(np.median(times)),float(np.percentile(times,95))

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--device',default='cuda'); p.add_argument('--plan-only',action='store_true'); p.add_argument('--output',type=Path,default=ROOT/'results/dataset_v2/final_test'); p.add_argument('--benchmark-repeats',type=int,default=100); a=p.parse_args()
    if a.benchmark_repeats<1: p.error('benchmark-repeats must be positive')
    base=ROOT/'results/dataset_v2/multi_seed'; data=ROOT/'data/dataset_v2'; out=a.output.resolve()
    jobs=[]
    for name,experiment in MODELS.items():
        for seed in SEEDS:
            folder=base/name if experiment is None else base/'ablation'/experiment
            path=folder/f'seed_{seed}'; summary=json.loads((path/'summary.json').read_text(encoding='utf-8')); cfg=summary['config']
            expected={'mlp_v3':'mlp_v2','lstm_v3':'lstm_v2'}.get(name,name) if experiment is None else ('gru' if experiment=='no_attention' else 'gru_attention')
            if cfg['seed']!=seed or cfg['model']!=expected or not (path/'best.pt').is_file(): raise ValueError(f'Invalid run: {path}')
            if experiment is not None and cfg.get('experiment')!=experiment: raise ValueError(f'Experiment mismatch: {path}')
            jobs.append((name,seed,path,summary,experiment))
    print(f'{len(jobs)} frozen checkpoints; primary: angles_only / seed_7')
    if a.plan_only:
        for name,seed,path,_,_ in jobs: print(name,seed,path)
        return
    if out.exists(): raise FileExistsError(f'Output already exists: {out}; choose a new --output')
    device=torch.device(a.device)
    if device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; use --device cpu')
    meta=pd.read_csv(data/'splits/split_manifest.csv',dtype={'video_id':str,'subject_id':str})
    if not meta.video_id.is_unique or meta.groupby('subject_id').split.nunique().max()!=1: raise ValueError('Split leakage or duplicate IDs')
    with np.load(data/'normalized/test.npz',allow_pickle=False) as d:
        x=d['X']; y=d['y'].astype(int); ids=d['video_ids'].astype(str); names=d['feature_names'].astype(str).tolist()
    test=meta[meta.split=='test'].set_index('video_id');
    if len(ids)!=23 or x.shape!=(23,60,24) or not np.isfinite(x).all() or len(set(ids))!=len(ids) or set(ids)!=set(test.index): raise ValueError('Unexpected test data')
    test=test.loc[ids].reset_index()
    if not np.array_equal(y,test.label_id.to_numpy()) or not np.isin(y,[0,1,2]).all(): raise ValueError('Test label mismatch')
    # Preflight all model configurations and checkpoint shapes before evaluation.
    prepared=[]
    for name,seed,path,s,experiment in jobs:
        cfg=s['config']; ck=torch.load(path/'best.pt',map_location='cpu',weights_only=True)
        if ck['config']!=cfg or ck['epoch']!=s['best_epoch'] or list(ck['class_names'])!=CLASSES: raise ValueError(f'Checkpoint metadata mismatch: {path}')
        cols=select_columns(names,experiment) if experiment is not None else list(range(24 if cfg['use_mask'] else 12))
        if experiment is not None and (cfg['selected_columns']!=cols or cfg['selected_features']!=[names[i] for i in cols]): raise ValueError(f'Feature mismatch: {path}')
        size=60*len(cols) if cfg['model'].startswith('mlp') else len(cols)
        if size!=cfg['input_size']: raise ValueError(f'Input size mismatch: {path}')
        model=MODEL_REGISTRY[cfg['model']](size); model.load_state_dict(ck['model_state_dict'],strict=True)
        if sum(q.numel() for q in model.parameters())!=s['parameters']: raise ValueError(f'Parameter mismatch: {path}')
        prepared.append((name,seed,path,s,cols,model))
    out.mkdir(parents=True); rows=[]; groups=[]; predictions=[]; reports=[]
    torch.set_num_threads(1)
    for name,seed,path,s,cols,model in prepared:
        inp=torch.from_numpy(np.ascontiguousarray(x[:,:,cols],dtype=np.float32)); model.to(device).eval()
        with torch.inference_mode(): prob=model(inp.to(device)).softmax(dim=1).cpu().numpy()
        if not np.isfinite(prob).all(): raise ValueError(f'Nonfinite probabilities: {path}')
        pred=prob.argmax(1); m=metrics(y,pred,prob)
        cpu_med,cpu_p95=benchmark(model,inp,torch.device('cpu'),a.benchmark_repeats)
        gpu_med=gpu_p95=None
        if device.type=='cuda': gpu_med,gpu_p95=benchmark(model,inp,device,a.benchmark_repeats)
        row=dict(model=name,seed=seed,primary=name=='angles_only' and seed==7,parameters=s['parameters'],checkpoint_bytes=(path/'best.pt').stat().st_size,checkpoint_sha256=hashlib.sha256((path/'best.pt').read_bytes()).hexdigest(),cpu_ms=cpu_med,cpu_p95_ms=cpu_p95,gpu_ms=gpu_med,gpu_p95_ms=gpu_p95,**m); rows.append(row)
        rep=classification_report(y,pred,labels=[0,1,2],target_names=CLASSES,zero_division=0,output_dict=True)
        reports.append(dict(model=name,seed=seed,confusion_matrix=confusion_matrix(y,pred,labels=[0,1,2]).tolist(),classification_report=rep))
        for field in ['source','subject_id','camera_type']:
            for value in test[field].unique():
                mask=test[field].to_numpy()==value
                # Group macro F1 averages only classes actually present in the group's ground truth.
                g=metrics(y[mask],pred[mask],prob[mask]); labels=np.unique(y[mask]); g['macro_f1']=precision_recall_fscore_support(y[mask],pred[mask],labels=labels,average='macro',zero_division=0)[2]
                groups.append(dict(model=name,seed=seed,group_type=field,group=str(value),classes_present=len(labels),**g))
        for i,r in test.iterrows(): predictions.append(dict(model=name,seed=seed,video_id=r.video_id,source=r.source,subject_id=r.subject_id,camera_type=r.camera_type,y_true=int(y[i]),y_pred=int(pred[i]),**{f'prob_{c}':float(prob[i,j]) for j,c in enumerate(CLASSES)}))
        print(name,seed,'accuracy',round(m['accuracy'],4),'F1',round(m['macro_f1'],4),flush=True)
        model.cpu()
    runs=pd.DataFrame(rows); runs.to_csv(out/'test_runs.csv',index=False)
    agg=runs.groupby('model',sort=False).agg(n=('seed','size'),accuracy_mean=('accuracy','mean'),accuracy_std=('accuracy','std'),f1_mean=('macro_f1','mean'),f1_std=('macro_f1','std'),f1_min=('macro_f1','min'),f1_max=('macro_f1','max'),loss_mean=('loss','mean'),parameters=('parameters','first'),cpu_ms_mean=('cpu_ms','mean'),gpu_ms_mean=('gpu_ms','mean')).reset_index()
    agg.to_csv(out/'test_summary.csv',index=False); pd.DataFrame(groups).to_csv(out/'group_metrics.csv',index=False); pd.DataFrame(predictions).to_csv(out/'test_predictions.csv',index=False)
    (out/'classification_reports.json').write_text(json.dumps(reports,indent=2),encoding='utf-8')
    primary=runs[runs.primary].iloc[0].to_dict(); (out/'primary_model.json').write_text(json.dumps(primary,indent=2),encoding='utf-8')
    print(agg.to_string(index=False)); print('Saved:',out)

if __name__=='__main__': main()
