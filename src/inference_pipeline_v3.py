"""Frozen Angles Only inference. Single subject, multiple completed movement cycles."""
import argparse, json, time, hashlib
from pathlib import Path
import numpy as np
import cv2
from feature_extractor_v2 import extract_features, FEATURE_NAMES
from preprocessing import resample_sequence
from normalization import transform
from action_detector_v3 import Settings, segment_actions
ROOT=Path(__file__).resolve().parents[1]
CHECKPOINT=ROOT/'results/dataset_v2/multi_seed/ablation/angles_only/seed_7/best.pt'
SCALER=ROOT/'data/dataset_v2/normalized/scaler.npz'
CONFIG=ROOT/'config/action_v3_optimized.json'
CLASSES=['squat','semi_squat','stoop']
ANGLES=FEATURE_NAMES[:4]
EXPECTED_HASH='ae8fe2a93e8dd36997aebbf4d48b4180cc0e3ab3c1a582ef90aaa885c9be5363'

class Pipeline:
    def __init__(self, device='cuda', weights='yolo26n-pose.pt', checkpoint=CHECKPOINT, scaler=SCALER, config=CONFIG):
        import torch
        from ultralytics import YOLO
        from models.gru_attention import GRUAttention
        self.settings=Settings(**json.loads(Path(config).read_text(encoding='utf-8')))
        self.torch=torch; self.device=torch.device(device)
        if self.device.type=='cuda' and not torch.cuda.is_available(): raise RuntimeError('CUDA unavailable; select cpu')
        self.pose=YOLO(weights)
        checkpoint=Path(checkpoint)
        if hashlib.sha256(checkpoint.read_bytes()).hexdigest()!=EXPECTED_HASH: raise ValueError('Checkpoint hash differs from frozen seed 7 model')
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True); cfg=ck['config']
        with np.load(scaler,allow_pickle=False) as s:
            self.mean=s['mean']; self.std=s['std']; names=s['feature_names'].astype(str).tolist()
        if names!=list(FEATURE_NAMES) or self.mean.shape!=(12,) or self.std.shape!=(12,) or not np.isfinite(self.mean).all() or not np.isfinite(self.std).all() or (self.std<=0).any(): raise ValueError('Scaler mismatch')
        self.cols=[0,1,2,3,12,13,14,15]
        if cfg['selected_columns']!=self.cols or cfg['selected_features']!=ANGLES+[n+'_valid' for n in ANGLES] or cfg['seed']!=7 or list(ck['class_names'])!=CLASSES or cfg['input_size']!=8: raise ValueError('Checkpoint feature contract mismatch')
        self.model=GRUAttention(8).to(self.device).eval(); self.model.load_state_dict(ck['model_state_dict'],strict=True)
    def sync(self):
        if self.device.type=='cuda': self.torch.cuda.synchronize(self.device)
    def extract(self,path,progress=None):
        cap=cv2.VideoCapture(str(path)); fps=cap.get(cv2.CAP_PROP_FPS); total=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); poses=[]; boxes=[]; batch=[]; multi=0
        if not cap.isOpened() or not np.isfinite(fps) or fps<=0: cap.release(); raise ValueError('Cannot decode video or FPS')
        def flush():
            nonlocal multi
            for r in self.pose.predict(batch,imgsz=640,conf=.25,device=str(self.device),verbose=False):
                k=np.full((17,3),np.nan,np.float32); k[:,2]=0; box=None
                n=0 if r.keypoints is None else len(r.keypoints)
                if n>1: multi+=1
                if n==1:
                    k=r.keypoints.data[0].cpu().numpy().astype(np.float32); box=r.boxes.xyxy[0].cpu().numpy(); k[~(np.isfinite(k).all(1)&(k[:,2]>=.5)),:2]=np.nan
                poses.append(k); boxes.append(box)
            batch.clear()
            if progress: progress(min(1,len(poses)/max(total,len(poses),1)))
        try:
            while True:
                ok,frame=cap.read()
                if not ok: break
                batch.append(frame)
                if len(batch)==8: flush()
            if batch: flush()
        finally: cap.release()
        if not poses: raise ValueError('No frames decoded')
        if multi: raise ValueError(f'{multi} frames contain multiple detected people. V2 refuses mixed-person videos; use one person only.')
        # Reject obvious identity discontinuity even if only one person is detected at a time.
        prev=None
        for i,b in enumerate(boxes):
            if b is None: continue
            if prev is not None:
                j,p=prev; c=(b[:2]+b[2:])/2; pc=(p[:2]+p[2:])/2; scale=max(1,np.linalg.norm(p[2:]-p[:2]))
                if (i-j)/fps>1 or np.linalg.norm(c-pc)/scale>max(.45,1.5*(i-j)/fps): raise ValueError('Pose continuity lost; possible subject switch or long occlusion.')
            prev=(i,b)
        return np.stack(poses),np.arange(len(poses))/fps,float(fps)
    def classify(self,k,t,event):
        sl=slice(event['start_frame'],event['end_frame']+1); f,_,m=extract_features(k[sl],t[sl]); x,mask,rt=resample_sequence(f,m,t[sl],60)
        coverage=mask[:,:4].mean(0); result=dict(event,coverage=coverage.tolist())
        # Conservative provisional quality gates; missing knee alone is allowed with masks.
        if coverage[1:].mean()<.65 or coverage[2]<.65 or coverage.mean()<.55:
            return dict(result,status='low_pose_quality')
        z=transform(x,mask,self.mean,self.std)[:,self.cols]
        inp=self.torch.from_numpy(z[None]).to(self.device)
        self.sync(); start=time.perf_counter()
        with self.torch.inference_mode(): logits,att=self.model(inp,return_attention=True); prob=logits.softmax(1).cpu().numpy()[0]; att=att.cpu().numpy()[0]
        self.sync(); ms=(time.perf_counter()-start)*1000
        return dict(result,status='ok',prediction=CLASSES[int(prob.argmax())],probabilities=dict(zip(CLASSES,map(float,prob))),classifier_ms=ms,attention=att.tolist(),angles=np.where(mask[:,:4],x[:,:4],np.nan).tolist(),relative_seconds=rt.tolist())
    def analyze(self,path,progress=None,pose_output=None):
        start=time.perf_counter(); k,t,fps=self.extract(path,progress); self.sync(); pose_s=time.perf_counter()-start
        if pose_output is not None:
            np.savez_compressed(pose_output,keypoints=k,timestamps=t,fps=fps)
        return self.analyze_pose(k,t,fps,pose_s,start)
    def analyze_pose(self,k,t,fps,pose_s=0.,start=None):
        if start is None: start=time.perf_counter()
        start_seg=time.perf_counter(); events,score,warnings=segment_actions(k,t,self.settings); segmentation_s=time.perf_counter()-start_seg
        results=[]
        for e in events:
            try: results.append(self.classify(k,t,e))
            except ValueError as exc: results.append(dict(e,status='feature_error',error=str(exc)))
        return dict(detector='v3_optimized',verification='pose_only_unverified',fps=fps,frames=len(t),pose_seconds=pose_s,segmentation_seconds=segmentation_s,total_seconds=time.perf_counter()-start,events=results,warnings=warnings,timing='frame_index/fps (constant-frame-rate assumption)',keypoints=k,timestamps=t,score=score)

def public_report(result):
    def clean(v):
        if isinstance(v,float) and not np.isfinite(v): return None
        if isinstance(v,list): return [clean(x) for x in v]
        if isinstance(v,dict): return {k:clean(x) for k,x in v.items()}
        return v
    return clean({k:v for k,v in result.items() if k not in ('keypoints','timestamps','score')})

def main():
    p=argparse.ArgumentParser(); p.add_argument('video',type=Path); p.add_argument('--device',default='cuda'); p.add_argument('--weights',default='yolo26n-pose.pt'); p.add_argument('--output',type=Path,default=ROOT/'results/demo_v2'); a=p.parse_args()
    r=Pipeline(a.device,a.weights).analyze(a.video,lambda p:print(f'Pose {p:.0%}',flush=True)); a.output.mkdir(parents=True,exist_ok=True)
    dest=a.output/f'{a.video.stem}_{time.time_ns()}.json'; dest.write_text(json.dumps(public_report(r),indent=2,allow_nan=False),encoding='utf-8'); print(dest)
if __name__=='__main__': main()
