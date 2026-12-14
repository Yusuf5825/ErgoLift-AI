"""Replay the seven V1 experiments on a separate reviewed dataset; validation only."""
import argparse, json, subprocess, sys
from pathlib import Path
import pandas as pd
from ergolift.paths import ROOT
RUNS=['mlp','mlp_v2','mlp_v3','lstm','lstm_v2','lstm_v3','gru']
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--device',default='cuda')
    p.add_argument('--plan-only',action='store_true')
    p.add_argument('--models',nargs='+',choices=RUNS,default=RUNS)
    a=p.parse_args()
    data=ROOT/'data/dataset_v2/normalized'; out=ROOT/'results/dataset_v2'
    for s in ['train','val']:
        if not (data/f'{s}.npz').is_file(): raise FileNotFoundError(data/f'{s}.npz')
    plans=[]
    for run in dict.fromkeys(a.models):
        cfg=json.loads((ROOT/'results'/run/'summary.json').read_text(encoding='utf-8'))['config']
        dest=out/run
        cmd=[sys.executable,'-u',str(ROOT/'src/train.py'),'--data-dir',str(data),'--output',str(dest),'--device',a.device]
        keys={'model':'model','epochs':'epochs','batch_size':'batch','seed':'seed','lr':'lr','weight_decay':'weight-decay','patience':'patience','scheduler':'scheduler','min_lr':'min-lr','min_epochs':'min-epochs','grad_clip':'grad-clip','label_smoothing':'label-smoothing'}
        defaults={'scheduler':'plateau','min_lr':0.0,'min_epochs':0,'grad_clip':0.0,'label_smoothing':0.0}
        for k,flag in keys.items(): cmd+=['--'+flag,str(cfg[k] if k in cfg else defaults[k])]
        if not cfg['use_mask']: cmd+=['--no-mask']
        if dest.exists(): raise FileExistsError(f'{dest} exists; refusing overwrite')
        plans.append((run,cmd)); print(subprocess.list2cmdline(cmd),flush=True)
    if a.plan_only:return
    for run,cmd in plans: subprocess.run(cmd,cwd=ROOT,check=True)
    rows=[]
    for run in RUNS:
        v2=out/run/'val_metrics.json'
        if not v2.exists():continue
        row={'model':run}
        for version,folder in [('v1',ROOT/'results'/run),('v2',out/run)]:
            m=json.loads((folder/'val_metrics.json').read_text()); s=json.loads((folder/'summary.json').read_text())
            for k in ['accuracy','macro_f1','precision','recall','loss']: row[f'{version}_{k}']=m[k]
            row[f'{version}_parameters']=s['parameters']
        row['delta_f1']=row['v2_macro_f1']-row['v1_macro_f1']; rows.append(row)
    pd.DataFrame(rows).to_csv(out/'comparison.csv',index=False)
    print(pd.DataFrame(rows).to_string(index=False))
if __name__=='__main__':main()
