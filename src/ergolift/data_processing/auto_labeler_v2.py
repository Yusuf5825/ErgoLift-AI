"""ErgoLift pilot pseudo-labels. Run from project root; keep manual labels."""
from pathlib import Path
import argparse
import cv2
import numpy as np
import pandas as pd
from ergolift.data_processing.feature_extractor import knee_flexion, trunk_inclination

from ergolift.paths import ROOT
SIDES = {'left': [5,11,13,15], 'right': [6,12,14,16]}


def classify(k, t):
    # Pilot operational thresholds, NOT validated clinical cutoffs.
    if k >= 105 and t <= 65:
        return 'squat'
    if k <= 45 and t >= 60:
        return 'stoop'
    if 55 <= k < 105 and 25 <= t <= 85:
        return 'semi_squat'
    return 'uncertain'


def analyze(row, model, conf, sample_fps):
    path = Path(row.video_path)
    if not path.is_absolute(): path = ROOT / path
    cap = cv2.VideoCapture(str(path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if not cap.isOpened() or not np.isfinite(fps) or fps <= 0 or count <= 0:
            raise ValueError('Invalid video metadata')
        start, end = float(row.action_start_video_second), float(row.action_end_video_second)
        if not np.isfinite([start,end]).all() or not 0 <= start < end or start >= count/fps:
            raise ValueError(f'Invalid action timestamps: start={start}, end={end}, duration={count/fps:.2f}')
        lo = max(0, round((start-1.0)*fps))
        hi = min(count-1, round(min(start+0.75, end)*fps))
        stride = max(1, round(fps/sample_fps))
        samples = {side: [] for side in SIDES}
        cap.set(cv2.CAP_PROP_POS_FRAMES, lo)
        sampled = 0
        for idx in range(lo, hi+1):
            ok, frame = cap.read()
            if not ok: break
            if (idx-lo)%stride: continue
            sampled += 1
            r = model.predict(frame, conf=0.5, verbose=False)[0]
            if r.keypoints is None or len(r.keypoints)!=1: continue
            points = r.keypoints.data[0].cpu().numpy()
            if points.shape != (17,3): continue
            for side, ids in SIDES.items():
                p = points[ids]
                q = float(p[:,2].min())
                if not np.isfinite(p).all() or q < conf: continue
                if np.any(np.all(p[:,:2]==0,axis=1)): continue
                s,h,k,a = p[:,:2]
                k,t = knee_flexion(h,k,a),trunk_inclination(s,h)
                if np.isfinite([k,t]).all(): samples[side].append((idx/fps,float(k),float(t),q))
        # Keep a consistent anatomical side throughout each clip.
        side = max(samples, key=lambda s: (len(samples[s]), sum(a[3] for a in samples[s])))
        a = np.asarray(samples[side])
        n = len(a)
        coverage = n/max(1,sampled)
        out = dict(auto_label='uncertain',auto_status='low_quality',sampled_frames=sampled,valid_frames=n,coverage=coverage,selected_side=side,review_required=True)
        if n<5 or coverage<0.5: return out
        # Select bent phase using simultaneous angles (not independent maxima).
        # Use local medians around candidate peak, not isolated frame spikes.
        scores = a[:,1]+a[:,2]
        smoothed = np.array([np.median(scores[np.abs(a[:,0]-t)<=0.15]) for t in a[:,0]])
        center = a[np.argmax(smoothed),0]
        local = a[np.abs(a[:,0]-center)<=0.20]
        k,t = np.median(local[:,1:3],axis=0)
        label = classify(k,t)
        agreement = np.mean([classify(x,y)==label for x,y in local[:,1:3]])
        out.update(knee_flexion_deg=k,trunk_inclination_deg=t,peak_second=center,peak_frames=len(local),agreement=agreement,candidate_label=label)
        if len(local)<3 or label=='uncertain' or agreement<0.6:
            out['auto_status']='ambiguous'
        else:
            out.update(auto_label=label,auto_status='ok',review_required=(str(row.camera_type).lower()!='side' or label!=row.lifting_technique or center<=lo/fps+0.15 or center>=hi/fps-0.15))
        return out
    finally:
        cap.release()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--weights',default='yolo26n-pose.pt')
    p.add_argument('--input',type=Path,default=ROOT/'data/processed/lifting_labels.csv')
    p.add_argument('--output',type=Path,default=ROOT/'data/processed/lifting_auto_labels_v2.csv')
    p.add_argument('--conf',type=float,default=0.5)
    p.add_argument('--sample-fps',type=float,default=15)
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve(): raise ValueError('Input and output must differ')
    if not 0<args.conf<=1 or args.sample_fps<=0: raise ValueError('Invalid sampling settings')
    df=pd.read_csv(args.input,keep_default_na=False)
    from ultralytics import YOLO
    print(f'Loading YOLO; {len(df)} videos',flush=True)
    model=YOLO(args.weights)
    rows=[]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    for i,row in enumerate(df.itertuples(index=False),1):
        record=row._asdict()
        try: record.update(analyze(row,model,args.conf,args.sample_fps))
        except Exception as e: record.update(auto_label='uncertain',auto_status='error',review_required=True,error_message=str(e))
        rows.append(record)
        print(f'[{i}/{len(df)}] {row.video}: {record["auto_label"]} ({record["auto_status"]})',flush=True)
        tmp=args.output.with_suffix('.tmp')
        pd.DataFrame(rows).to_csv(tmp,index=False,encoding='utf-8-sig'); tmp.replace(args.output)
    out=pd.DataFrame(rows)
    print(out.auto_status.value_counts()); print(pd.crosstab(out.lifting_technique,out.auto_label)); print('Saved:',args.output)

if __name__=='__main__': main()
