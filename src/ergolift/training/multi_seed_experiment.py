"""Repeat Dataset V2 validation experiments with fixed splits and five seeds."""
import argparse
import json
import subprocess
import sys
from pathlib import Path
import pandas as pd

from ergolift.paths import ROOT
SEEDS = [42, 123, 2026, 7, 99]
MODELS = {'mlp': None, 'mlp_v2': None, 'mlp_v3': None,
          'lstm': None, 'lstm_v2': None, 'lstm_v3': None, 'gru': 'no_attention', 'gru_attention': 'baseline',
          'angles_only': 'angles_only', 'no_mask': 'no_mask', 'no_velocity': 'no_velocity', 'no_knee': 'no_knee'}
FILES = ['best.pt', 'summary.json', 'val_metrics.json', 'history.csv', 'val_predictions.csv']

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def summarize(out, models, seeds):
    rows = []
    for name in models:
        for seed in seeds:
            path = out / name / f'seed_{seed}' if MODELS[name] is None else out / 'ablation' / MODELS[name] / f'seed_{seed}'
            if not all((path / f).is_file() for f in FILES):
                raise RuntimeError(f'Incomplete experiment: {path}')
            s = read_json(path / 'summary.json'); m = read_json(path / 'val_metrics.json')
            if s['config']['seed'] != seed:
                raise ValueError(f'Seed mismatch: {path}')
            rows.append(dict(model=name, seed=seed, accuracy=m['accuracy'], macro_f1=m['macro_f1'], val_loss=m['loss'], parameters=s['parameters'], best_epoch=s['best_epoch'], training_seconds=s['training_seconds'], **{c+'_recall':m['classification_report'][c]['recall'] for c in ('squat','semi_squat','stoop')}))
    df = pd.DataFrame(rows)
    agg = df.groupby('model',sort=False).agg(n=('seed','size'), accuracy_mean=('accuracy','mean'), accuracy_std=('accuracy','std'), f1_mean=('macro_f1','mean'), f1_std=('macro_f1','std'), f1_min=('macro_f1','min'), f1_max=('macro_f1','max'), loss_mean=('val_loss','mean'), loss_std=('val_loss','std'), parameters=('parameters','first'), training_seconds_mean=('training_seconds','mean')).reset_index()
    agg = agg.sort_values(['f1_mean','f1_std','loss_mean','parameters'],ascending=[False,True,True,True])
    df.to_csv(out/'runs.csv',index=False); agg.to_csv(out/'summary.csv',index=False)
    print(agg.to_string(index=False))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda'); p.add_argument('--seeds',nargs='+',type=int,default=SEEDS)
    p.add_argument('--models',nargs='+',choices=MODELS,default=list(MODELS))
    p.add_argument('--output',type=Path,default=ROOT/'results/dataset_v2/multi_seed')
    p.add_argument('--plan-only',action='store_true'); a=p.parse_args()
    models=list(dict.fromkeys(a.models)); seeds=list(dict.fromkeys(a.seeds)); out=a.output.resolve()
    data=ROOT/'data/dataset_v2/normalized'; src=ROOT/'src'; results=ROOT/'results/dataset_v2'
    for path in [data/'train.npz',data/'val.npz',src/'train.py',src/'ablation_study.py']:
        if not path.is_file(): raise FileNotFoundError(path)
    cfg=read_json(results/'gru_attention/summary.json')['config']
    # GRU uses the identical configuration as the attention ablations.
    if 'gru' in models:
        g=read_json(results/'gru/summary.json')['config']
        for k in ('lr','weight_decay','batch_size','epochs','patience','scheduler','min_lr','min_epochs','grad_clip','label_smoothing','use_mask'):
            if g[k]!=cfg[k]: raise ValueError(f'GRU and attention training settings differ: {k}')
    jobs=[]
    for name in models:
        if MODELS[name] is not None:
            continue
        c=read_json(results/name/'summary.json')['config']
        expected={'mlp_v3':'mlp_v2','lstm_v3':'lstm_v2'}.get(name,name)
        if c['model']!=expected: raise ValueError(f'Unexpected architecture for {name}: {c["model"]}')
        for seed in seeds:
            target=out/name/f'seed_{seed}'
            cmd=[sys.executable,'-u',str(src/'train.py'),'--model',c['model'],'--device',a.device,'--data-dir',str(data),'--output',str(target),'--seed',str(seed)]
            for key,flag in [('lr','lr'),('weight_decay','weight-decay'),('batch_size','batch'),('epochs','epochs'),('patience','patience'),('scheduler','scheduler'),('min_lr','min-lr'),('min_epochs','min-epochs'),('grad_clip','grad-clip'),('label_smoothing','label-smoothing')]:
                cmd += ['--'+flag,str(c[key])]
            if not c['use_mask']: cmd += ['--no-mask']
            jobs.append((target,cmd))
    exps=[MODELS[m] for m in models if MODELS[m] is not None and not all(all((out/'ablation'/MODELS[m]/f'seed_{seed}'/f).is_file() for f in FILES) for seed in seeds)]
    if exps:
        jobs.append((None,[sys.executable,'-u',str(src/'ablation_study.py'),'--device',a.device,'--data-dir',str(data),'--output',str(out/'ablation'),'--experiments',*exps,'--seeds',*map(str,seeds)]))
    print(f'{len(models)*len(seeds)} requested validation experiments; output: {out}')
    for name in models:
        base=out/name if MODELS[name] is None else out/'ablation'/MODELS[name]
        missing=[seed for seed in seeds if not all((base/f'seed_{seed}'/f).is_file() for f in FILES)]
        print(f'{name}: {len(seeds)-len(missing)} complete, pending seeds: {missing}')
    for target,cmd in jobs:
        print(subprocess.list2cmdline(cmd),flush=True)
        if target is not None and target.exists():
            if all((target/f).is_file() for f in FILES): print('Skipping completed:',target); continue
            raise FileExistsError(f'Incomplete run: {target}')
        if not a.plan_only: subprocess.run(cmd,cwd=ROOT,check=True)
    if not a.plan_only:
        complete_models=[]
        for name in MODELS:
            base=out/name if MODELS[name] is None else out/'ablation'/MODELS[name]
            if all(all((base/f'seed_{seed}'/f).is_file() for f in FILES) for seed in seeds):
                complete_models.append(name)
        summarize(out,complete_models,seeds)

if __name__=='__main__': main()
