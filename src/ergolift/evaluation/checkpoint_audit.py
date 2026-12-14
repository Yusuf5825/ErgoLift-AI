"""Audit real local weights and optionally reproduce frozen test predictions."""
import hashlib
import numpy as np
import pandas as pd
from model_benchmark import ROOT,CLASSES,MODELS,checkpoint_path

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest() if p.is_file() else None

def audit(t,p,replay=False,device='cpu',progress=None):
    import torch
    from train import MODEL_REGISTRY
    from ablation_study import select_columns
    from feature_extractor_v2 import FEATURE_NAMES
    names=list(FEATURE_NAMES)+[n+'_valid' for n in FEATURE_NAMES]; scaler=ROOT/'data/dataset_v2/normalized/scaler.npz'; test=ROOT/'data/dataset_v2/normalized/test.npz'
    info={'scaler_sha256':sha(scaler),'test_sha256':sha(test),'scaler_status':'not checked','test_status':'not requested'}
    try:
        with np.load(scaler,allow_pickle=False) as f:
            assert f['feature_names'].astype(str).tolist()==list(FEATURE_NAMES) and f['mean'].shape==f['std'].shape==(12,) and np.isfinite(f['mean']).all() and np.isfinite(f['std']).all() and (f['std']>0).all()
        info['scaler_status']='schema ok; historical hash unavailable'
    except Exception as e: info['scaler_status']=f'error: {e}'
    x=y=ids=None
    if replay:
        try:
            with np.load(test,allow_pickle=False) as f:
                x,y,ids=f['X'],f['y'].astype(int),f['video_ids'].astype(str); assert f['feature_names'].astype(str).tolist()==names
            assert x.shape==(23,60,24) and y.shape==(23,) and len(set(ids))==23 and np.isfinite(x).all() and set(ids)==set(p.video_id)
            info['test_status']='schema ok'
        except Exception as e: x=None; info['test_status']=f'error: {e}'
    rows=[]
    for i,j in enumerate(t.to_dict('records')):
        m,s=j['model'],int(j['seed']); path=checkpoint_path(m,s); r=dict(model=m,seed=s,path=str(path),expected_sha256=j['checkpoint_sha256'],actual_sha256=sha(path),status='error'); model=None
        try:
            if r['actual_sha256']!=r['expected_sha256']: raise ValueError('Eksik checkpoint veya SHA-256 uyuşmazlığı')
            ck=torch.load(path,map_location='cpu',weights_only=True); cfg=ck['config']; exp=MODELS[m]; expected=({'mlp_v3':'mlp_v2','lstm_v3':'lstm_v2'}.get(m,m) if exp is None else ('gru' if exp=='no_attention' else 'gru_attention'))
            if cfg['model']!=expected or cfg['seed']!=s or list(ck['class_names'])!=CLASSES: raise ValueError('Mimari/seed/sınıf uyuşmazlığı')
            cols=select_columns(names,exp) if exp is not None else list(range(24 if cfg['use_mask'] else 12))
            if exp is not None and (cfg.get('experiment')!=exp or cfg['selected_columns']!=cols or cfg['selected_features']!=[names[k] for k in cols]): raise ValueError('Özellik sırası uyuşmuyor')
            size=60*len(cols) if expected.startswith('mlp') else len(cols)
            if cfg['input_size']!=size: raise ValueError('Giriş boyutu uyuşmuyor')
            model=MODEL_REGISTRY[expected](size); model.load_state_dict(ck['model_state_dict'],strict=True); model.eval(); assert sum(q.numel() for q in model.parameters())==j['parameters']
            r.update(status='verified',input_size=size,input_features=len(cols),features=', '.join(names[k] for k in cols),replay_status='not requested')
            if replay:
                if x is None: raise ValueError('Test tensoru doğrulanamadı')
                ref=p[(p.model==m)&(p.seed==s)].set_index('video_id').loc[ids]; assert np.array_equal(y,ref.y_true.to_numpy())
                with torch.inference_mode(): prob=model.to(device)(torch.from_numpy(np.ascontiguousarray(x[:,:,cols],dtype=np.float32)).to(device)).softmax(1).cpu().numpy()
                delta=float(np.max(np.abs(prob-ref[['prob_'+c for c in CLASSES]].to_numpy()))); matches=int((prob.argmax(1)==ref.y_pred.to_numpy()).sum()); r.update(replay_status='matched' if matches==23 and delta<=1e-4 else 'difference',matched_labels=matches,max_probability_delta=delta)
        except Exception as e: r.update(status='error',error=f'{type(e).__name__}: {e}')
        finally:
            if model is not None: model.cpu()
            rows.append(r)
            if progress: progress((i+1)/len(t))
    return {'metadata':info,'rows':pd.DataFrame(rows).astype(object).where(pd.notna(pd.DataFrame(rows)),None).to_dict('records')}
