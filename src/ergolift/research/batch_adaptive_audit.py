import argparse,json,csv,time
from pathlib import Path
from object_detector_v6 import DEFAULT_CLASSES
from adaptive_detection import AdaptiveDetector as Detector
from inference_pipeline_adaptive import verify_video
from ergolift.paths import ROOT
def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit',type=Path,required=True); p.add_argument('--input',type=Path,default=ROOT/'data/demo_validation/development'); p.add_argument('--device',default='cuda'); p.add_argument('--weights',default='yolov8s-worldv2.pt'); p.add_argument('--sample-fps',type=float,default=10); a=p.parse_args()
    if not 0<a.sample_fps<=30: p.error('sample-fps must be 0–30')
    paths=sorted(a.audit.glob('*/report.json')); assert paths,'No cached V4 reports found'
    out=ROOT/'results/demo_adaptive_audit'/str(time.time_ns()); out.mkdir(parents=True)
    (out/'config.json').write_text(json.dumps(dict(audit=str(a.audit),weights=a.weights,classes=DEFAULT_CLASSES,sample_fps=a.sample_fps,imgsz=960,roi_imgsz=640,mode="cached_pose_adaptive_objects"),indent=2))
    d=Detector(a.device,a.weights); rows=[]; summaries=[]
    for path in paths:
        r=json.loads(path.read_text()); rel=r['video']; video=a.input/rel; folder=out/path.parent.name; folder.mkdir(); print(rel,flush=True)
        try:
            r,tracks=verify_video(video,r,path.parent/'poses.npz',d,a.sample_fps)
            (folder/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
            (folder/'object_tracks.json').write_text(json.dumps({i:[[f,b.tolist(),c] for f,b,c in v] for i,v in tracks.items()}))
            decisions=[]
            for person in r['people']:
                for e in person['events']:
                    v=e['object_verification']; decisions.append(v['decision']); rows.append(dict(video=rel,track_id=person['track_id'],start_sec=e['start_sec'],end_sec=e['end_sec'],prediction=e.get('prediction'),verification=v['decision'],reason=v['reason'],evidence=json.dumps(v['evidence'])))
            summaries.append(dict(video=rel,status='ok',candidates=len(decisions),lift_supported=decisions.count('lift_supported'),lowering_supported=decisions.count('lowering_supported'),uncertain=decisions.count('uncertain'),object_seconds=r['object_seconds'],error=''))
        except Exception as exc: summaries.append(dict(video=rel,status='error',error=str(exc))); print('ERROR',exc)
    for name,data,fields in [('verification_candidates.csv',rows,'video track_id start_sec end_sec prediction verification reason evidence'),('video_summary.csv',summaries,'video status candidates lift_supported lowering_supported uncertain object_seconds error')]:
        with (out/name).open('w',newline='',encoding='utf-8-sig') as f: w=csv.DictWriter(f,fieldnames=fields.split()); w.writeheader(); w.writerows(data)
    print(out)
if __name__=='__main__': main()
