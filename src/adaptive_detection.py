"""Person-centric detection. Only real detector observations enter HOI."""
import numpy as np
from object_tracker_v6 import ObjectTracker


def valid(k):
    return np.isfinite(k).all(axis=1) & (k[:,2]>=.5)


def regions(k, width, height):
    good=valid(k); p=k[good,:2]
    if len(p)<4: return []
    a,b=p.min(0),p.max(0)
    if good[[5,6,11,12]].all():
        scale=np.linalg.norm(k[[5,6],:2].mean(0)-k[[11,12],:2].mean(0))
    else: scale=.32*np.linalg.norm(b-a)
    scale=max(35.,float(scale),.22*np.linalg.norm(b-a))
    def crop(a,b):
        x1,y1=np.floor(np.maximum(a,0)).astype(int); x2,y2=np.ceil(np.minimum(b,[width,height])).astype(int)
        return (x1,y1,x2,y2) if x2-x1>=32 and y2-y1>=32 else None
    out=[crop(a-scale*.65,b+scale*.85)]
    for i in (9,10):
        if good[i]: out.append(crop(k[i,:2]-scale*1.05,k[i,:2]+scale*1.05))
    # Hands can overlap; retain only distinct regions.
    unique=[]
    for r in out:
        if r is not None and not any(iou(r,q)>.8 for q in unique): unique.append(r)
    return unique


def iou(a,b):
    a,b=np.asarray(a),np.asarray(b); inter=np.maximum(0,np.minimum(a[2:],b[2:])-np.maximum(a[:2],b[:2])).prod()
    return float(inter/max(1.,(a[2:]-a[:2]).prod()+(b[2:]-b[:2]).prod()-inter))


def merge(detections):
    # One observation per physical box where overlap is high; avoid combining
    # adjacent boxes simply because their centres are close.
    kept=[]
    for b,c in sorted(detections,key=lambda x:x[1],reverse=True):
        if not any(iou(b,a)>.5 for a,_ in kept): kept.append((np.asarray(b,float),float(c)))
    return kept


class AdaptiveDetector:
    def __init__(self,device='cuda',weights='yolov8s-worldv2.pt',classes=None):
        from object_detector_v6 import DEFAULT_CLASSES
        from ultralytics import YOLOWorld
        self.model=YOLOWorld(weights); self.model.set_classes(classes or DEFAULT_CLASSES); self.device=device
    def detect(self,frame,imgsz,conf):
        r=self.model.predict(frame,device=self.device,imgsz=imgsz,conf=conf,iou=.45,agnostic_nms=True,verbose=False)[0]
        return [(b.astype(float),float(c)) for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()) if np.isfinite(b).all() and np.all(b[2:]>b[:2])]
    def predict(self,frame,people):
        h,w=frame.shape[:2]; out=self.detect(frame,960,.15); rois=[]
        for k in people:
            for r in regions(k,w,h):
                if not any(iou(r,q)>.8 for q in rois): rois.append(r)
        for x1,y1,x2,y2 in rois:
            for b,c in self.detect(frame[y1:y2,x1:x2],640,.15):
                # Ignore crop-clipped boxes; full-frame and larger crops remain available.
                if (b[0]<2 and x1>0) or (b[1]<2 and y1>0) or (b[2]>x2-x1-2 and x2<w) or (b[3]>y2-y1-2 and y2<h): continue
                out.append((b+np.array([x1,y1,x1,y1]),c))
        return merge(out)


class VisualTracker(ObjectTracker):
    """Optical flow helps associate detections, never supplies HOI observations."""
    def __init__(self,fps):
        super().__init__(fps); self.gray=None; self.prev=None
    def update_visual(self,f,detections,frame):
        import cv2
        gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        # Association hints from reliable forward/backward flow only, for short gaps.
        hints={}
        if self.gray is not None and 0<(f-self.prev)/self.fps<=.25:
            for tid,obs in self.tracks.items():
                last,b,_=obs[-1]
                if last!=self.prev: continue
                x1,y1,x2,y2=np.round(b).astype(int); h,w=gray.shape
                x1,x2=np.clip([x1,x2],0,w); y1,y2=np.clip([y1,y2],0,h)
                if x2-x1<8 or y2-y1<8: continue
                p=cv2.goodFeaturesToTrack(self.gray[y1:y2,x1:x2],maxCorners=24,qualityLevel=.02,minDistance=5)
                if p is None or len(p)<4: continue
                p=p+np.array([x1,y1],np.float32); q,s,_=cv2.calcOpticalFlowPyrLK(self.gray,gray,p,None)
                if q is None: continue
                back,s2,_=cv2.calcOpticalFlowPyrLK(gray,self.gray,q,None)
                if back is None: continue
                ok=(s.ravel()>0)&(s2.ravel()>0)&(np.linalg.norm((back-p).reshape(-1,2),axis=1)<2)
                if ok.sum()<4: continue
                delta=(q-p).reshape(-1,2)[ok]; d=np.median(delta,axis=0)
                if np.median(np.linalg.norm(delta-d,axis=1))>5: continue
                if np.linalg.norm(d)>np.linalg.norm(b[2:]-b[:2]): continue
                hints[tid]=d
        # Keep actual observed boxes intact; use flow only for assignment.
        self._associate(f,detections,hints)
        self.gray=gray; self.prev=f
    def _associate(self,f,detections,hints):
        from scipy.optimize import linear_sum_assignment
        active=[i for i,v in self.tracks.items() if 0<(f-v[-1][0])/self.fps<=.65]
        cost=np.full((len(active),len(detections)),1e6)
        for j,i in enumerate(active):
            v=self.tracks[i]; last,a,_=v[-1]; ac=(a[:2]+a[2:])/2; size=np.linalg.norm(a[2:]-a[:2]); pred=ac.copy()
            if len(v)>1:
                prev,b,_=v[-2]; shift=(ac-(b[:2]+b[2:])/2)*(f-last)/max(1,last-prev)
                pred+=shift*min(1,1.5*size/max(np.linalg.norm(shift),1))
            if i in hints: pred=ac+hints[i]
            for k,(b,c) in enumerate(detections):
                bc=(b[:2]+b[2:])/2; bs=np.linalg.norm(b[2:]-b[:2]); scale=max(size,bs,1)
                d=np.linalg.norm(pred-bc)/scale; raw=np.linalg.norm(ac-bc)/scale
                if min(d,raw)<.9 and raw<2 and .45<bs/max(size,1)<2.2:
                    cost[j,k]=.7*d+.3*raw+.25*abs(np.log(bs/size))+.1*(1-c)
        used=set()
        if cost.size:
            for j,k in zip(*linear_sum_assignment(cost)):
                if cost[j,k]<1e5:
                    b,c=detections[k]; self.tracks[active[j]].append((f,np.asarray(b),c)); used.add(k)
        for k,(b,c) in enumerate(detections):
            if k not in used:
                self.tracks[self.next_id]=[(f,np.asarray(b),c)]; self.next_id+=1
