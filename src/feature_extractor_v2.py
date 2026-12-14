import numpy as np


def calculate_angle(a, b, c):

    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    c = np.asarray(c, dtype=float)

    ba = a - b
    bc = c - b

    denominator = (
        np.linalg.norm(ba)
        * np.linalg.norm(bc)
    )

    if denominator < 1e-8:
        return np.nan

    cosine = np.dot(ba, bc) / denominator

    cosine = np.clip(cosine, -1.0, 1.0)

    return np.degrees(np.arccos(cosine))


def knee_flexion(hip, knee, ankle):

    return 180 - calculate_angle(
        hip, knee, ankle
    )


def trunk_inclination(shoulder, hip):

    shoulder = np.asarray(shoulder)
    hip = np.asarray(hip)

    vertical = hip + np.array([0, -100])

    return calculate_angle(
        shoulder,
        hip,
        vertical
    )
def classify_lifting(knee, trunk):

    if not np.isfinite([knee, trunk]).all():
        return "uncertain"

    if knee >= 110 and trunk <= 40:
        return "squat"

    elif knee <= 45 and trunk >= 60:
        return "stoop"

    elif 60 <= knee < 110 and 25 <= trunk <= 70:
        return "semi_squat"

    return "uncertain"

# Feature engineering (keeps the original labeling API above).
FEATURE_NAMES = [
    'knee_flexion', 'hip_flexion', 'trunk_inclination',
    'thigh_inclination', 'hip_displacement', 'shoulder_displacement',
    'wrist_relative_height', 'hip_velocity', 'shoulder_velocity',
    'knee_angular_velocity', 'hip_angular_velocity', 'trunk_angular_velocity'
]


def fill_short_gaps(values, times, max_gap=5, max_seconds=0.22):
    """Interpolate internal gaps only, using real timestamps."""
    out = np.asarray(values, dtype=float).copy()
    good = np.flatnonzero(np.isfinite(out))
    for a, b in zip(good[:-1], good[1:]):
        if 0 < b-a-1 <= max_gap and times[b]-times[a] <= max_seconds:
            out[a:b+1] = np.interp(times[a:b+1], times[[a,b]], out[[a,b]])
    return out


def extract_features(keypoints, timestamps, min_conf=0.5):
    """Return T x 12 features, observed mask and usable mask. NaNs retained."""
    k = np.asarray(keypoints, dtype=float)
    t = np.asarray(timestamps, dtype=float)
    if k.ndim != 3 or k.shape[1:] != (17,3) or t.shape != (len(k),):
        raise ValueError('Invalid pose or timestamp shape')
    if len(t)<3 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid timestamps')
    valid = np.isfinite(k).all(axis=2) & (k[:,:,2]>=min_conf)
    xy = k[:,:,:2].copy()
    xy[~valid] = np.nan
    sides = [(5,11,13,15,9),(6,12,14,16,10)]
    # Choose one anatomical side per feature per clip, avoiding frame-wise switches.
    def choose(fn, ids):
        options=[]
        for side in sides:
            joints=[side[i] for i in ids]
            values=np.array([fn(*xy[f,joints]) for f in range(len(t))], dtype=float)
            ok=np.isfinite(values)
            quality=float(k[:,joints,2][ok].mean()) if ok.any() else 0.
            options.append((int(ok.sum()), quality, values))
        return max(options,key=lambda item:item[:2])[2]
    torso=[]
    for s,h,_,_,_ in sides:
        lengths=np.linalg.norm(xy[:,s]-xy[:,h],axis=1)
        torso.extend(lengths[np.isfinite(lengths)&(lengths>1e-6)])
    if not torso:
        raise ValueError('No reliable torso scale')
    scale=float(np.median(torso))
    def displacement(j):
        values=choose(lambda a: -a[1]/scale,[j])
        good=values[np.isfinite(values)]
        return values-good[0] if len(good) else values
    raw=np.column_stack([
        choose(knee_flexion,[1,2,3]),
        choose(lambda s,h,n:180-calculate_angle(s,h,n),[0,1,2]),
        choose(trunk_inclination,[0,1]),
        choose(lambda h,n:calculate_angle(n,h,h+np.array([0,100.])),[1,2]),
        displacement(1), displacement(0),
        choose(lambda w,h:(h[1]-w[1])/scale,[4,1])
    ])
    observed=np.isfinite(raw)
    base=np.column_stack([fill_short_gaps(raw[:,i],t) for i in range(7)])
    # Median smoothing within contiguous valid runs only; never bridge long gaps.
    for j in range(7):
        x=base[:,j].copy()
        for i in range(1,len(t)-1):
            if np.isfinite(x[i-1:i+2]).all():
                base[i,j]=np.median(x[i-1:i+2])
    def velocity(x):
        out=np.full(len(t),np.nan)
        good=np.isfinite(x[:-1]) & np.isfinite(x[1:]) & (np.diff(t)<=0.22)
        out[1:][good]=np.diff(x)[good]/np.diff(t)[good]
        return out
    derivative_ids=[4,5,0,1,2]
    features=np.column_stack([base]+[velocity(base[:,j]) for j in derivative_ids])
    obs_vel=np.column_stack([np.r_[False, observed[:-1,j]&observed[1:,j]&(np.diff(t)<=0.22)] for j in derivative_ids])
    usable=np.isfinite(features)
    observed=np.column_stack([observed,obs_vel]) & usable
    return features.astype(np.float32), observed, usable


def main():
    import argparse
    from pathlib import Path
    import pandas as pd
    root=Path(__file__).resolve().parents[1]
    p=argparse.ArgumentParser(description='Extract movement features from action report')
    p.add_argument('--input',type=Path,default=root/'data/processed/action_detection_report.csv')
    p.add_argument('--output',type=Path,default=root/'data/processed/features')
    p.add_argument('--limit',type=int)
    args=p.parse_args()
    df=pd.read_csv(args.input)
    if args.limit is not None: df=df.head(args.limit)
    args.output.mkdir(parents=True,exist_ok=True)
    report=[]
    for _,row in df.iterrows():
        vid=str(row.video_id)
        meta={name:row.get(name,'') for name in ['video_id','label','subject_id','source','camera_type','pose_model','detection_method']}
        try:
            if row.status!='ok': raise ValueError(str(row.get('error','Invalid action')))
            path=Path(row.pose_path)
            if not path.is_absolute(): path=root/path
            with np.load(path,allow_pickle=False) as data:
                a,b=int(row.start_frame),int(row.end_frame)
                if not 0<=a<b<len(data['keypoints']): raise ValueError('Invalid action bounds')
                k=data['keypoints'][a:b+1]; t=data['timestamps'][a:b+1]
            x,obs,mask=extract_features(k,t)
            dest=args.output/f'{vid}.npz'
            np.savez_compressed(dest,features=x,observed_mask=obs,valid_mask=mask,timestamps=t-t[0],feature_names=np.asarray(FEATURE_NAMES))
            report.append({**meta,'status':'ok','feature_path':str(dest),'frames':len(t),'observed_coverage':obs.mean(),'usable_coverage':mask.mean(),**{f'{n}_coverage':mask[:,i].mean() for i,n in enumerate(FEATURE_NAMES)}})
            print(f'{vid}: {x.shape} | usable {mask.mean():.1%}',flush=True)
        except Exception as e:
            report.append({**meta,'status':'error','error':str(e)})
            print(f'{vid}: ERROR {e}',flush=True)
    report_path=args.output.parent/('feature_extraction_pilot_report.csv' if args.limit is not None else 'feature_extraction_report.csv')
    pd.DataFrame(report).to_csv(report_path,index=False)
    print('Report:',report_path,flush=True)


if __name__=='__main__':
    main()
