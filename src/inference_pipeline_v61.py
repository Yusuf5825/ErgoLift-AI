"""Add object evidence to a V4 report; cached pose/classifier outputs remain unchanged."""
import json,time
from pathlib import Path
import numpy as np
from object_tracker_v6 import ObjectTracker
from action_verifier_v61 import verify, guard_shared_objects

def verify_video(video,report,poses,detector,sample_fps=10):
    import cv2
    fps=float(report['fps']); n=int(report['frames']); step=max(1,round(fps/sample_fps)); tracker=ObjectTracker(fps)
    windows=[(max(0,e['start_frame']-step),min(n-1,e['end_frame']+step)) for p in report['people'] for e in p['events']]
    cap=cv2.VideoCapture(str(video)); start=time.perf_counter(); sampled=0
    if not cap.isOpened(): raise ValueError('Cannot open video')
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS)-fps)>.05: raise ValueError('Video FPS differs from cached report')
        f=0
        while f<n:
            ok=cap.grab()
            if not ok: break
            if f%step==0 and any(a<=f<=b for a,b in windows):
                ok,frame=cap.retrieve()
                if not ok: raise ValueError(f'Cannot decode frame {f}')
                tracker.update(f,detector.predict(frame)); sampled+=1
            f+=1
        if f!=n: raise ValueError('Frame count differs from cached report')
    finally: cap.release()
    with np.load(poses,allow_pickle=False) as z:
        for p in report['people']:
            k=z[f"keypoints_{p['track_id']}"]
            if k.shape!=(n,17,3): raise ValueError('Pose shape mismatch')
            for e in p['events']:
                e['object_verification']=verify(e,k,tracker.tracks,fps)
    guard_shared_objects(report)
    report.update(verification='object_evidence_v2_1',object_seconds=time.perf_counter()-start,object_sampled_frames=sampled)
    return report,tracker.tracks
