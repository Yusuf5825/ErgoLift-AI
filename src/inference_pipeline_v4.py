"""Per-track inference using the unchanged V3 detector and frozen classifier."""
import argparse,json,time
from pathlib import Path
import numpy as np
from inference_pipeline_v3 import Pipeline as FrozenPipeline, public_report, ROOT, ANGLES, CONFIG, EXPECTED_HASH
from person_tracker import extract_tracks, split_bouts, confirmed_bout, dense_pose

class Pipeline(FrozenPipeline):
    def __init__(self,device='cuda',weights='yolo26n-pose.pt',*args,tracker='bytetrack.yaml',**kwargs):
        super().__init__(device,weights,*args,**kwargs)
        self.weights=weights; self.tracker=tracker; self.used=False

    def analyze(self,path,progress=None,pose_output=None):
        start=time.perf_counter()
        # A new model/predictor for each subsequent video prevents tracker state leaking across videos.
        if self.used:
            from ultralytics import YOLO
            self.pose=YOLO(self.weights)
        self.used=True
        tracks,n,fps,diagnostics=extract_tracks(self.pose,path,self.device,progress,self.tracker)
        self.sync(); pose_s=time.perf_counter()-start
        t=np.arange(n)/fps; people={}; audit=[]; warnings=[]; segmentation_s=0.
        for tid,obs in sorted(tracks.items()):
            bouts=split_bouts(obs,fps,self.settings.max_pose_gap)
            good=[b for b in bouts if confirmed_bout(b,fps)]
            row=dict(track_id=tid,observed_frames=len(obs),first_sec=obs[0].frame/fps,last_sec=obs[-1].frame/fps,bouts=len(bouts),confirmed_bouts=len(good),status='confirmed' if good else 'short_track',mean_confidence=float(np.mean([o.confidence for o in obs])))
            audit.append(row)
            if not good: continue
            k=dense_pose([o for b in good for o in b],n); score=np.full(n,np.nan); events=[]; ws=[]
            if len(bouts)>1: ws.append(f'Track {tid}: split into {len(bouts)} continuity bouts; no cross-gap classification.')
            for bi,b in enumerate(good,1):
                lo,hi=b[0].frame,b[-1].frame+1
                try:
                    if hi-lo<10: raise ValueError('Track segment too short')
                    r=self.analyze_pose(k[lo:hi],t[lo:hi],fps)
                    score[lo:hi]=r['score']; segmentation_s+=r['segmentation_seconds']
                    for e in r['events']:
                        e=dict(e,track_id=tid,bout_id=bi)
                        for field in ('start_frame','end_frame','peak_frame'): e[field]+=lo
                        events.append(e)
                    ws.extend(f'Track {tid}, bout {bi}: {w}' for w in r['warnings'])
                except ValueError as exc: ws.append(f'Track {tid}, bout {bi}: {exc}')
            people[tid]=dict(detector='v3_optimized',verification='pose_only_unverified',track_id=tid,fps=fps,frames=n,events=events,warnings=ws,keypoints=k,timestamps=t,score=score,total_seconds=0.)
            warnings.extend(ws)
        if not people: warnings.append('No confirmed person track. No classification performed.')
        if len(people)>1: warnings.append('Multiple track IDs: may include fragmented identities; not a verified unique-person count.')
        diagnostics.update(confirmed_tracks=len(people),short_tracks=len(tracks)-len(people))
        if pose_output is not None:
            np.savez_compressed(pose_output,timestamps=t,fps=fps,track_ids=np.array(list(people),dtype=int),**{f'keypoints_{tid}':r['keypoints'] for tid,r in people.items()})
        total=time.perf_counter()-start
        for r in people.values(): r['total_seconds']=total
        return dict(detector='v3_optimized',verification='pose_only_unverified',tracker=self.tracker,fps=fps,frames=n,pose_seconds=pose_s,segmentation_seconds=segmentation_s,total_seconds=total,people=people,track_audit=audit,tracking=diagnostics,warnings=warnings)

def report_all(r):
    return {**{k:v for k,v in r.items() if k!='people'},'people':[public_report(p) for p in r['people'].values()]}

def main():
    p=argparse.ArgumentParser(); p.add_argument('video',type=Path); p.add_argument('--device',default='cuda'); p.add_argument('--weights',default='yolo26n-pose.pt'); p.add_argument('--tracker',choices=['bytetrack.yaml','botsort.yaml'],default='bytetrack.yaml'); p.add_argument('--output',type=Path,default=ROOT/'results/demo_v4'); a=p.parse_args()
    r=Pipeline(a.device,a.weights,tracker=a.tracker).analyze(a.video,lambda f:print(f'\rPose tracking {f:.0%}',end='',flush=True)); a.output.mkdir(parents=True,exist_ok=True)
    dest=a.output/f'{a.video.stem}_{time.time_ns()}.json'; dest.write_text(json.dumps(report_all(r),indent=2,allow_nan=False),encoding='utf-8'); print('\n',dest)
if __name__=='__main__': main()
