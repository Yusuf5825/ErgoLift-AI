"""Dataset V2 feature ablations; train/validation only, no original file changes."""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from dataset import LiftingDataset
from train import fit, seed_everything, MODEL_REGISTRY

ROOT = Path(__file__).resolve().parents[1]
ANGLES = ['knee_flexion', 'hip_flexion', 'trunk_inclination', 'thigh_inclination']
EXPERIMENTS = ['baseline', 'no_mask', 'no_velocity', 'angles_only', 'no_knee', 'no_attention']


def select_columns(names, experiment):
    features = names[:12]
    if len(names) != 24 or names[12:] != [f'{n}_valid' for n in features]:
        raise ValueError('Unexpected normalized feature layout')
    keep = [i for i, n in enumerate(features) if (
        (experiment != 'no_velocity' or not n.endswith('velocity')) and
        (experiment != 'angles_only' or n in ANGLES) and
        (experiment != 'no_knee' or not n.startswith('knee_')))]
    return keep if experiment == 'no_mask' else keep + [i+12 for i in keep]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--seeds', nargs='+', type=int, default=[42])
    p.add_argument('--experiments', nargs='+', choices=EXPERIMENTS, default=EXPERIMENTS)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data/dataset_v2/normalized')
    p.add_argument('--output', type=Path, default=ROOT/'results/dataset_v2/ablation')
    p.add_argument('--plan-only', action='store_true')
    a = p.parse_args()
    cfg0 = json.loads((ROOT/'results/dataset_v2/gru_attention/summary.json').read_text(encoding='utf-8'))['config']
    if cfg0['model'] != 'gru_attention' or not cfg0['use_mask']:
        raise ValueError('Expected masked GRU Attention baseline')
    with np.load(a.data_dir/'train.npz', allow_pickle=False) as d:
        names = d['feature_names'].astype(str).tolist()
    with np.load(a.data_dir/'val.npz', allow_pickle=False) as d:
        if names != d['feature_names'].astype(str).tolist(): raise ValueError('Feature order mismatch')
    plans = [(e,s,select_columns(names,e)) for e in dict.fromkeys(a.experiments) for s in dict.fromkeys(a.seeds)]
    for e,s,cols in plans:
        print(e, s, len(cols), [names[i] for i in cols])
    if a.plan_only: return
    device = torch.device(a.device)
    for e,s,cols in plans:
        out = a.output/e/f'seed_{s}'
        if out.exists():
            if all((out/f).exists() for f in ['summary.json','val_metrics.json','best.pt','history.csv','val_predictions.csv']):
                print('Skipping completed:',out); continue
            raise FileExistsError(f'Incomplete run: {out}; use a new output directory or remove incomplete run manually')
        seed_everything(s)
        tr = LiftingDataset('train', a.data_dir, use_mask=True)
        va = LiftingDataset('val', a.data_dir, use_mask=True)
        tr.X = tr.X[:,:,cols].contiguous(); va.X = va.X[:,:,cols].contiguous()
        arch = 'gru' if e == 'no_attention' else 'gru_attention'
        cfg = dict(cfg0, model=arch, seed=s, input_size=len(cols), use_mask=e!='no_mask', experiment=e, selected_columns=cols, selected_features=[names[i] for i in cols])
        model = MODEL_REGISTRY[arch](len(cols))
        out.mkdir(parents=True, exist_ok=False)
        fit(model, DataLoader(tr,batch_size=cfg['batch_size'],shuffle=True,generator=torch.Generator().manual_seed(s)), DataLoader(va,batch_size=cfg['batch_size']), device,out,epochs=cfg['epochs'],lr=cfg['lr'],weight_decay=cfg['weight_decay'],patience=cfg['patience'],config=cfg,scheduler_type=cfg['scheduler'],min_lr=cfg['min_lr'],min_epochs=cfg['min_epochs'],grad_clip=cfg['grad_clip'],label_smoothing=cfg['label_smoothing'])
    rows=[]
    for path in sorted(a.output.glob('*/seed_*/summary.json')):
        su=json.loads(path.read_text(encoding='utf-8')); c=su['config']
        m=json.loads((path.parent/'val_metrics.json').read_text(encoding='utf-8'))
        rows.append(dict(experiment=c['experiment'],seed=c['seed'],input_size=c['input_size'],parameters=su['parameters'],best_epoch=su['best_epoch'],training_seconds=su['training_seconds'],accuracy=m['accuracy'],macro_f1=m['macro_f1'],val_loss=m['loss'],squat_recall=m['classification_report']['squat']['recall'],semi_squat_recall=m['classification_report']['semi_squat']['recall'],stoop_recall=m['classification_report']['stoop']['recall']))
    df=pd.DataFrame(rows)
    base=df[df.experiment=='baseline'].set_index('seed').macro_f1
    df['delta_f1_pp']=100*(df.macro_f1-df.seed.map(base))
    df.to_csv(a.output/'comparison.csv',index=False)
    print(df.to_string(index=False))

if __name__=='__main__': main()
