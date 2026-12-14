"""Frozen classifier comparison, using a shared archived pose sequence. No training."""
import hashlib, json, time
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'benchmark_data'
MODELS={'mlp':None,'mlp_v2':None,'mlp_v3':None,'lstm':None,'lstm_v2':None,'lstm_v3':None,'gru':'no_attention','gru_attention':'baseline','angles_only':'angles_only','no_mask':'no_mask','no_velocity':'no_velocity','no_knee':'no_knee'}
NAMES=dict(zip(MODELS,['MLP V1','MLP V2','MLP V3','LSTM V1','LSTM V2','LSTM V3','GRU','GRU + Attention','Angles Only (Ana model)','No Mask','No Velocity','No Knee']))
CLASSES=['squat','semi_squat','stoop']
PRIMARY=('angles_only',7)

def read_data():
    v=pd.read_csv(DATA/'validation_runs.csv'); t=pd.read_csv(DATA/'test_runs.csv'); p=pd.read_csv(DATA/'test_predictions.csv')
    if len(v)!=60 or len(t)!=60 or len(p)!=1380 or v.duplicated(['model','seed']).any() or t.duplicated(['model','seed']).any(): raise ValueError('Benchmark veri bütünlüğü hatası')
    if set(v.model)!=set(MODELS) or set(t.model)!=set(MODELS): raise ValueError('Model listesi uyuşmuyor')
    return v,t,p

def representatives(v):
    return v.sort_values(['macro_f1','val_loss','seed'],ascending=[False,True,True]).drop_duplicates('model').set_index('model').loc[list(MODELS)].reset_index()

def checkpoint_path(name,seed):
    base=ROOT/'results/dataset_v2/multi_seed'; exp=MODELS[name]
    return (base/name if exp is None else base/'ablation'/exp)/f'seed_{seed}'/'best.pt'

def plan(v,t,all_seeds=False):
    rows=v if all_seeds else representatives(v)
    return rows.merge(t[['model','seed','checkpoint_sha256','parameters']],on=['model','seed'],suffixes=('','_test')).to_dict('records')

def fingerprint(jobs,device):
    h=hashlib.sha256(('benchmark-v1:'+device).encode()); h.update(Path(__file__).read_bytes()); scaler=ROOT/'data/dataset_v2/normalized/scaler.npz'
    for p in [scaler,ROOT/'src/feature_extractor_v2.py',ROOT/'src/preprocessing.py',ROOT/'src/normalization.py',ROOT/'src/train.py',ROOT/'src/ablation_study.py',*sorted((ROOT/'src/models').glob('*.py'))]:
        h.update(p.name.encode()); h.update(p.read_bytes() if p.exists() else b'missing')
    for j in jobs:
        p=checkpoint_path(j['model'],j['seed']); h.update(str(p).encode()); h.update(p.read_bytes() if p.exists() else b'missing')
    return h.hexdigest()

def event_inputs(full):
    from feature_extractor_v2 import extract_features,FEATURE_NAMES
    from preprocessing import resample_sequence
    from normalization import transform
    with np.load(ROOT/'data/dataset_v2/normalized/scaler.npz',allow_pickle=False) as s:
        mean,std=s['mean'],s['std']; names=s['feature_names'].astype(str).tolist()
    if names!=list(FEATURE_NAMES) or mean.shape!=(12,) or std.shape!=(12,) or not np.isfinite(mean).all() or not np.isfinite(std).all() or (std<=0).any(): raise ValueError('Scaler/özellik sözleşmesi uyuşmuyor')
    features=names+[n+'_valid' for n in names]; out=[]
    for tid,p in full['people'].items():
        k=np.asarray(p['keypoints'],dtype=float); t=np.asarray(p['timestamps'],dtype=float)
        for i,e in enumerate(p['events'],1):
            row=dict(event=f'ID {tid} / {i}',start_sec=e['start_sec'],end_sec=e['end_sec'],verification=e.get('object_verification',{}).get('decision','uncertain'),primary_prediction=e.get('prediction'),primary_status=e.get('status'))
            try:
                if e.get('status')!='ok': raise ValueError('Ana model kalite kontrolünden geçmedi')
                sl=slice(int(e['start_frame']),int(e['end_frame'])+1); f,_,m=extract_features(k[sl],t[sl]); x,mask,_=resample_sequence(f,m,t[sl],60); z=transform(x,mask,mean,std)
                if z.shape!=(60,24) or not np.isfinite(z).all(): raise ValueError('Geçersiz 60 x 24 tensor')
                row['tensor']=z
            except Exception as exc: row['error']=str(exc)
            out.append(row)
    return features,out

def compare(full,jobs,device='cpu',progress=None):
    import torch
    from train import MODEL_REGISTRY
    from ablation_study import select_columns
    dev=torch.device(device)
    if dev.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA yok, CPU seçin.')
    names,events=event_inputs(full); rows=[]; errors=[]
    for ix,j in enumerate(jobs):
        name,seed=j['model'],int(j['seed']); path=checkpoint_path(name,seed); model=None
        try:
            if not path.is_file(): raise FileNotFoundError(str(path))
            if hashlib.sha256(path.read_bytes()).hexdigest()!=j['checkpoint_sha256']: raise ValueError('Checkpoint SHA-256 uyuşmuyor')
            ck=torch.load(path,map_location='cpu',weights_only=True); cfg=ck['config']; exp=MODELS[name]
            expected=({'mlp_v3':'mlp_v2','lstm_v3':'lstm_v2'}.get(name,name) if exp is None else ('gru' if exp=='no_attention' else 'gru_attention'))
            if cfg['model']!=expected or cfg['seed']!=seed or list(ck['class_names'])!=CLASSES: raise ValueError('Checkpoint yapı bilgisi uyuşmuyor')
            cols=select_columns(names,exp) if exp is not None else list(range(24 if cfg['use_mask'] else 12))
            if exp is not None and (cfg.get('experiment')!=exp or cfg['selected_columns']!=cols or cfg['selected_features']!=[names[i] for i in cols]): raise ValueError('Ablation özellikleri uyuşmuyor')
            size=60*len(cols) if expected.startswith('mlp') else len(cols)
            if size!=cfg['input_size']: raise ValueError('Input size uyuşmuyor')
            model=MODEL_REGISTRY[expected](size); model.load_state_dict(ck['model_state_dict'],strict=True); model.to(dev).eval()
            if sum(p.numel() for p in model.parameters())!=j['parameters']: raise ValueError('Parametre sayısı uyuşmuyor')
            for e in events:
                row={k:v for k,v in e.items() if k!='tensor'}; row.update(model=name,seed=seed,input_features=len(cols))
                if 'tensor' not in e: rows.append(dict(row,status='skipped')); continue
                x=torch.from_numpy(np.ascontiguousarray(e['tensor'][:,cols][None],dtype=np.float32)).to(dev)
                with torch.inference_mode():
                    for _ in range(3): model(x)
                    times=[]
                    for _ in range(10):
                        if dev.type=='cuda': torch.cuda.synchronize(dev)
                        start=time.perf_counter(); logits=model(x)
                        if dev.type=='cuda': torch.cuda.synchronize(dev)
                        times.append((time.perf_counter()-start)*1000)
                    prob=logits.softmax(1).cpu().numpy()[0]
                if not np.isfinite(prob).all(): raise ValueError('Geçersiz model çıktısı')
                pred=CLASSES[int(prob.argmax())]; rows.append(dict(row,status='ok',prediction=pred,median_ms=float(np.median(times)),**{f'prob_{c}':float(prob[i]) for i,c in enumerate(CLASSES)}))
        except Exception as exc: errors.append(dict(model=name,seed=seed,error=f'{type(exc).__name__}: {exc}'))
        finally:
            if model is not None: model.cpu()
            if progress: progress((ix+1)/len(jobs))
    return dict(rows=rows,errors=errors,device=device,checkpoints=len(jobs),event_count=len(events))
