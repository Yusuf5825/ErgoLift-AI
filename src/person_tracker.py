"""ByteTrack IDs are local to one video. Never concatenate different IDs."""
from dataclasses import dataclass
import numpy as np

@dataclass
class Observation:
    frame: int
    box: np.ndarray
    keypoints: np.ndarray
    confidence: float


def collect_result(result, frame, tracks):
    boxes=result.boxes
    if boxes is None or boxes.id is None or result.keypoints is None:
        return 0
    ids=boxes.id.cpu().numpy(); xy=boxes.xyxy.cpu().numpy(); conf=boxes.conf.cpu().numpy()
    kp=result.keypoints.data.cpu().numpy()
    if not (len(ids)==len(xy)==len(kp)==len(conf)):
        raise ValueError('Tracking result alignment mismatch')
    if len(set(ids.tolist()))!=len(ids):
        raise ValueError('Duplicate track ID within frame')
    for i,tid in enumerate(ids):
        if not np.isfinite(tid) or not np.isfinite(xy[i]).all(): continue
        k=np.array(kp[i],dtype=np.float32,copy=True)
        if k.shape!=(17,3): raise ValueError('Expected COCO 17 keypoints')
        valid=np.isfinite(k).all(1)&(k[:,2]>=.5)
        k[~valid,:2]=np.nan; k[~valid,2]=0
        tracks.setdefault(int(tid),[]).append(Observation(frame,xy[i].copy(),k,float(conf[i])))
    return len(ids)


def split_bouts(obs,fps,max_gap=.30):
    """Cut at long gaps or large jumps. Do not guess identity across cuts."""
    if not obs: return []
    groups=[[obs[0]]]
    for prev,cur in zip(obs,obs[1:]):
        dt=(cur.frame-prev.frame)/fps
        if dt<=0: raise ValueError('Track frames must increase')
        a,b=prev.box,cur.box
        scale=max(1.,np.linalg.norm(a[2:]-a[:2]))
        jump=np.linalg.norm((a[:2]+a[2:]-b[:2]-b[2:])/2)/scale
        if dt>max_gap or jump>max(.45,1.5*dt): groups.append([])
        groups[-1].append(cur)
    return groups


def confirmed_bout(obs,fps,min_seconds=.75):
    # At least three quarters of a second worth of observations in a one-second window.
    minimum=max(3,int(np.ceil(min_seconds*fps)))
    frames=np.array([o.frame for o in obs]); left=0
    for right in range(len(frames)):
        while frames[right]-frames[left]>=fps: left+=1
        if right-left+1>=minimum: return True
    return False


def dense_pose(obs,n):
    k=np.full((n,17,3),np.nan,np.float32); k[:,:,2]=0
    for o in obs: k[o.frame]=o.keypoints
    return k


def extract_tracks(model,path,device,progress=None,tracker='bytetrack.yaml'):
    import cv2
    cap=cv2.VideoCapture(str(path)); fps=float(cap.get(cv2.CAP_PROP_FPS)); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); opened=cap.isOpened(); cap.release()
    if not opened or not np.isfinite(fps) or fps<=0: raise ValueError('Video/FPS unavailable')
    tracks={}; n=0; multi=0; empty=0
    stream=model.track(source=str(path),stream=True,persist=True,tracker=tracker,imgsz=640,conf=.25,device=str(device),verbose=False,vid_stride=1)
    try:
        for i,r in enumerate(stream):
            count=collect_result(r,i,tracks); n=i+1
            multi+=count>1; empty+=count==0
            if progress: progress(min(1.,n/max(total,n,1)))
    finally:
        if hasattr(stream,'close'): stream.close()
    if not n: raise ValueError('No decoded frames')
    if progress: progress(1.)
    return tracks,n,fps,dict(multi_track_frames=multi,no_track_frames=empty,raw_track_ids=len(tracks),reported_video_frames=total)
