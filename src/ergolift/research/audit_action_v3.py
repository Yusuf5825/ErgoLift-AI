"""Audit manually annotated single-action clips; never reads test split."""
import argparse,json
from pathlib import Path
import numpy as np
import pandas as pd
from action_detector_v3 import Settings,prepare,detect_prepared
from ergolift.paths import ROOT
OUT=ROOT/'results/demo_action_audit_v3'

def load_data(split='train'):
    if split not in ('train','val'): raise ValueError('Test split is locked')
    base=ROOT/'data/dataset_v2'
    df=pd.read_csv(base/'action_detection_report.csv'); m=pd.read_csv(base/'splits/split_manifest.csv')
    df=df.merge(m[['video_id','split']],on='video_id',validate='one_to_one')
    rows=[]
    for r in df[df.split==split].to_dict('records'):
        try:
            p=Path(r['pose_path']); p=p if p.is_absolute() else ROOT/p
            with np.load(p,allow_pickle=False) as z: r['pose']=(z['keypoints'],z['timestamps'])
        except Exception as ex: r['load_error']=str(ex)
        rows.append(r)
    return rows

def evaluate(rows,cfg,prepared_cache=None,plot_dir=None):
    out=[]
    for r in rows:
        d=dict(video_id=r['video_id'],subject_id=r['subject_id'],label=r['label'],source=r['source'],manual_start=r['start_sec'],manual_end=r['end_sec'],iou=0.,n_detected=0,extra_actions=0)
        try:
            if 'load_error' in r: raise ValueError(r['load_error'])
            key=(r['video_id'],cfg.smooth_seconds)
            if prepared_cache is not None and key in prepared_cache: prep=prepared_cache[key]
            else:
                prep=prepare(*r['pose'],cfg)
                if prepared_cache is not None: prepared_cache[key]=prep
            events,score,warnings=detect_prepared(prep,cfg)
            def iou(e):
                a,b=r['start_sec'],r['end_sec']; c,f=e['start_sec'],e['end_sec']
                return max(0,min(b,f)-max(a,c))/max(1e-9,max(b,f)-min(a,c))
            d.update(n_detected=len(events),extra_actions=max(0,len(events)-1),status='missed',warnings='; '.join(warnings))
            if events:
                e=max(events,key=iou); v=iou(e)
                d.update(iou=v,status='ok' if v>0 else 'missed',auto_start=e['start_sec'],auto_end=e['end_sec'],core_end=e['core_end_sec'],start_error=e['start_sec']-r['start_sec'],end_error=e['end_sec']-r['end_sec'])
            if plot_dir is not None:
                import matplotlib.pyplot as plt
                t,a,speed=prep; fig,axs=plt.subplots(3,1,figsize=(10,7),sharex=True)
                axs[0].plot(t,score,label='Body score'); axs[0].axhline(cfg.start_threshold,ls='--'); axs[0].axhline(cfg.end_threshold,ls=':')
                axs[1].plot(t,a[:,3],label='Wrist relative x'); axs[1].plot(t,a[:,4],label='Wrist relative y'); axs[2].plot(t,speed,label='Relative wrist speed')
                for ax in axs:
                    ax.axvspan(r['start_sec'],r['end_sec'],alpha=.13,color='green',label='Manual')
                    for j,e in enumerate(events): ax.axvspan(e['start_sec'],e['end_sec'],alpha=.13,color='orange',label='Auto' if j==0 else None); ax.axvline(e['core_end_sec'],color='orange',ls=':')
                    ax.legend(loc='upper right')
                axs[-1].set_xlabel('Seconds'); fig.suptitle(r['video_id']); fig.tight_layout(); fig.savefig(plot_dir/(r['video_id']+'.png')); plt.close(fig)
        except Exception as ex: d.update(status='error',error=str(ex))
        out.append(d)
    return pd.DataFrame(out)

def summarize(df):
    matched=df[df.status=='ok']; n=len(df)
    return dict(n=n,matched=len(matched),missed=int((df.status=='missed').sum()),errors=int((df.status=='error').sum()),detection_rate=len(matched)/max(n,1),mean_iou_all=float(df.iou.mean()),mean_iou_matched=float(matched.iou.mean()),iou_ge_50=float((df.iou>=.5).mean()),iou_ge_80=float((df.iou>=.8).mean()),extra_actions=int(df.extra_actions.sum()),start_mae=float(matched.start_error.abs().mean()) if 'start_error' in matched else None,end_mae=float(matched.end_error.abs().mean()) if 'end_error' in matched else None,end_bias=float(matched.end_error.mean()) if 'end_error' in matched else None)

def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['train','val'],default='train'); p.add_argument('--config',type=Path); p.add_argument('--output',type=Path,default=OUT); p.add_argument('--plots',action='store_true'); a=p.parse_args()
    cfg=Settings(**json.loads(a.config.read_text())) if a.config else Settings(); a.output.mkdir(parents=True,exist_ok=True)
    plots=a.output/f'{a.split}_plots' if a.plots else None
    if plots: plots.mkdir(exist_ok=True)
    df=evaluate(load_data(a.split),cfg,plot_dir=plots); df.to_csv(a.output/f'{a.split}_audit.csv',index=False); s=summarize(df); print(json.dumps(s,indent=2)); (a.output/f'{a.split}_summary.json').write_text(json.dumps(s,indent=2))
if __name__=='__main__': main()
