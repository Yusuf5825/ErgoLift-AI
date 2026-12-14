"""Compare automatic intervals to manual V2 annotations on TRAIN only by default."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ergolift.detection.action_detector_v2 import segment_actions
from ergolift.paths import ROOT
def main():
    p=argparse.ArgumentParser(); p.add_argument('--split',choices=['train','val'],default='train'); p.add_argument('--output',type=Path,default=ROOT/'results/demo_action_audit'); a=p.parse_args()
    data=ROOT/'data/dataset_v2'; df=pd.read_csv(data/'action_detection_report.csv'); split=pd.read_csv(data/'splits/split_manifest.csv'); df=df.merge(split[['video_id','split']],on='video_id',validate='one_to_one'); rows=[]
    for _,r in df[df.split==a.split].iterrows():
        row=dict(video_id=r.video_id,label=r.label,source=r.source,manual_start=r.start_sec,manual_end=r.end_sec)
        try:
            path=Path(r.pose_path); path=path if path.is_absolute() else ROOT/path
            with np.load(path,allow_pickle=False) as d: events,_,warnings=segment_actions(d['keypoints'],d['timestamps'])
            def iou(e):
                l=max(r.start_sec,e['start_sec']); h=min(r.end_sec,e['end_sec']); return max(0,h-l)/max(1e-9,max(r.end_sec,e['end_sec'])-min(r.start_sec,e['start_sec']))
            row.update(n_detected=len(events),warnings='; '.join(warnings),status='ok' if events else 'missed')
            if events:
                e=max(events,key=iou); row.update(iou=iou(e),auto_start=e['start_sec'],auto_end=e['end_sec'],start_error=e['start_sec']-r.start_sec,end_error=e['end_sec']-r.end_sec)
        except Exception as e: row.update(status='error',error=str(e))
        rows.append(row)
    out=pd.DataFrame(rows); a.output.mkdir(parents=True,exist_ok=True); path=a.output/f'{a.split}_audit.csv'; out.to_csv(path,index=False); print(out.status.value_counts()); print(out.describe(include='number')); print(path)
if __name__=='__main__': main()
