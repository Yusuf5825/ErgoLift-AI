"""Random search on training subjects only; holdout is evaluated once after selection."""
import argparse,json
from dataclasses import asdict,replace
from pathlib import Path
import numpy as np
import pandas as pd
from action_detector_v3 import Settings
from ergolift.research.audit_action_v3 import load_data,evaluate,summarize,OUT

def main():
    p=argparse.ArgumentParser(); p.add_argument('--trials',type=int,default=40); p.add_argument('--seed',type=int,default=42); p.add_argument('--output',type=Path,default=OUT/'calibration'); a=p.parse_args()
    if a.trials<1: raise ValueError('trials must be positive')
    if (a.output/'best_config.json').exists(): raise FileExistsError('Use a new --output path; do not retune on the same holdout results')
    rows=load_data('train'); subjects=sorted({r['subject_id'] for r in rows}); rng=np.random.default_rng(a.seed)
    # Preserve at least one subject in each partition; all videos from a subject stay together.
    if len(subjects)<3: raise ValueError('Need at least three subjects')
    # Keep custom subjects in calibration if possible; cannot validate that domain with one training subject.
    eligible=[s for s in subjects if any(r['subject_id']==s and r['source']=='safelift' for r in rows)]
    if len(eligible)<2: eligible=subjects
    hold=set(rng.choice(eligible,size=min(len(eligible)-1,max(1,round(len(subjects)*.25))),replace=False).tolist())
    cal=[r for r in rows if r['subject_id'] not in hold]; check=[r for r in rows if r['subject_id'] in hold]
    a.output.mkdir(parents=True,exist_ok=True)
    pd.DataFrame([dict(video_id=r['video_id'],subject_id=r['subject_id'],source=r['source'],partition='holdout' if r['subject_id'] in hold else 'calibration') for r in rows]).to_csv(a.output/'partition.csv',index=False)
    space=dict(start_threshold=[.08,.10,.12,.15],end_threshold=[.04,.065,.08],min_peak=[.14,.18,.20,.24],rest_seconds=[.25,.35,.5],baseline_seconds=[.25,.45,.65],smooth_seconds=[.10,.15,.25],post_seconds=[2.,3.,4.,5.],arm_threshold=[.15,.22,.30],arm_speed=[.25,.35,.5],final_rest=[.25,.4,.6],post_grace=[.35,.6,.9])
    cache={}; history=[]; best=None; best_cfg=None
    for i in range(a.trials):
        cfg=Settings() if i==0 else replace(Settings(),**{k:float(rng.choice(v)) for k,v in space.items()})
        if cfg.end_threshold>=cfg.start_threshold: cfg=replace(cfg,end_threshold=cfg.start_threshold*.55)
        df=evaluate(cal,cfg,cache); s=summarize(df)
        objective=s['mean_iou_all']-.10*s['extra_actions']/len(cal)
        history.append(dict(trial=i,objective=objective,**s,**asdict(cfg))); print(f'{i+1}/{a.trials} objective={objective:.4f}',flush=True)
        if best is None or objective>best: best=objective; best_cfg=cfg
    pd.DataFrame(history).to_csv(a.output/'search_results.csv',index=False)
    (a.output/'best_config.json').write_text(json.dumps(asdict(best_cfg),indent=2))
    for name,subset in [('calibration',cal),('holdout',check)]:
        for version,cfg in [('default',Settings()),('optimized',best_cfg)]:
            df=evaluate(subset,cfg,cache); df.to_csv(a.output/f'{name}_{version}.csv',index=False); print(name,version,summarize(df))
    print('Holdout subjects:',sorted(hold)); print('Config:',a.output/'best_config.json')
if __name__=='__main__': main()
