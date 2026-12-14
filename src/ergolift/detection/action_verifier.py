"""Conservative image-plane load verification; not a learned classifier."""
import numpy as np

def verify(event, pose, tracks, fps):
    lo,hi=event['start_frame'],event['end_frame']; peak=event['peak_frame']
    torso=np.linalg.norm((pose[:,5,:2]+pose[:,6,:2])/2-(pose[:,11,:2]+pose[:,12,:2])/2,axis=1)
    scale=np.nanmedian(torso[lo:hi+1]); evidence=[]
    if not np.isfinite(scale) or scale<10: return dict(decision='uncertain',reason='invalid body scale',evidence=[])
    for tid,obs in tracks.items():
        rows=[(f,b,c) for f,b,c in obs if lo<=f<=hi]
        if len(rows)<4: continue
        # Require a coherent observed trajectory near a valid wrist; never fill missing detections.
        contacts=[]
        for f,b,c in rows:
            w=pose[f,[9,10],:2]; valid=np.isfinite(w).all(axis=1)&(pose[f,[9,10],2]>=.5)
            if not valid.any(): continue
            w=w[valid]; d=np.linalg.norm(w-np.clip(w,b[:2],b[2:]),axis=1).min()/scale
            if d<=.35: contacts.append((f,b,c))
        if len(contacts)<3: continue
        fs=np.array([x[0] for x in contacts]); ys=np.array([(x[1][1]+x[1][3])/2 for x in contacts]);
        # Robust endpoint medians, at least 0.4 seconds of contact.
        if (fs[-1]-fs[0])/fps<.4: continue
        n=max(1,min(3,len(ys)//3)); delta=float((np.median(ys[:n])-np.median(ys[-n:]))/scale)
        gaps=float(np.max(np.diff(fs))/fps); duration=(fs[-1]-fs[0])/fps
        # Require contact across an actual upward/downward interval, not isolated sightings.
        evidence.append(dict(object_track=int(tid),contact_samples=len(fs),contact_seconds=float(duration),max_contact_gap=gaps,vertical_rise=delta,mean_confidence=float(np.mean([x[2] for x in contacts])),first_frame=int(fs[0]),last_frame=int(fs[-1])))
    good=[x for x in evidence if x['max_contact_gap']<=.65 and abs(x['vertical_rise'])>=.40]
    up=[x for x in good if x['vertical_rise']>0]; down=[x for x in good if x['vertical_rise']<0]
    if up and not down: decision='lift_supported'; reason='near-wrist object trajectory rises'
    elif down and not up: decision='lowering_supported'; reason='near-wrist object trajectory descends'
    else: decision='uncertain'; reason='insufficient or conflicting object evidence'
    return dict(decision=decision,reason=reason,evidence=evidence)
