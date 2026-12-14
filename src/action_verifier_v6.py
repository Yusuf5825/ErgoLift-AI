"""Observed local trajectories; no imputed object evidence or forced labels."""
import numpy as np

def verify(event,pose,tracks,fps):
    lo,hi=event['start_frame'],event['end_frame']
    torso=np.linalg.norm(pose[:,[5,6],:2].mean(1)-pose[:,[11,12],:2].mean(1),axis=1)
    valid=np.isfinite(torso)&(pose[:,[5,6,11,12],2]>=.5).all(1)&(torso>10)
    scale=np.median(torso[lo:hi+1][valid[lo:hi+1]]) if valid[lo:hi+1].any() else np.nan
    evidence=[]
    if not np.isfinite(scale): return dict(decision='uncertain',reason='invalid body scale',evidence=[])
    for tid,obs in tracks.items():
        for hand in (9,10):
            rows=[]
            for f,b,c in obs:
                if not lo<=f<=hi: continue
                w=pose[f,hand,:2]; b=np.asarray(b)
                if pose[f,hand,2]<.5 or not np.isfinite(w).all(): continue
                if np.linalg.norm(w-np.clip(w,b[:2],b[2:]))/scale<=.40:
                    rows.append((f,(b[1]+b[3])/2,w[1],c))
            if len(rows)<4: continue
            # Search contiguous observed contact runs, not entire action endpoints.
            a=np.array(rows); groups=np.split(a,np.where(np.diff(a[:,0])/fps>.45)[0]+1)
            for g in groups:
                best={1:None,-1:None}
                for i in range(len(g)-3):
                    for j in range(i+3,len(g)):
                        dt=(g[j,0]-g[i,0])/fps
                        if dt<.35: continue
                        if dt>3: break
                        dy=(g[i,1]-g[j,1])/scale; wy=(g[i,2]-g[j,2])/scale
                        direction=1 if dy>0 else -1
                        if abs(dy)<.4 or direction*wy<.2: continue
                        diff=np.diff(g[i:j+1,1]); consistency=abs(dy*scale)/max(np.abs(diff).sum(),1e-6)
                        if consistency<.65: continue
                        if abs(dy-wy)>.65: continue
                        q=dict(object_track=int(tid),hand=hand,contact_samples=j-i+1,contact_seconds=float(dt),max_contact_gap=float(np.diff(g[i:j+1,0]).max()/fps),vertical_rise=float(dy),wrist_rise=float(wy),direction_consistency=float(consistency),mean_confidence=float(g[i:j+1,3].mean()),first_frame=int(g[i,0]),last_frame=int(g[j,0]))
                        if best[direction] is None or abs(dy)>abs(best[direction]['vertical_rise']): best[direction]=q
                evidence.extend(q for q in best.values() if q is not None)
    up=[q for q in evidence if q['vertical_rise']>0]; down=[q for q in evidence if q['vertical_rise']<0]
    if up and not down: decision='lift_supported'; reason='observed object and wrist rise together'
    elif down and not up: decision='lowering_supported'; reason='observed object and wrist descend together'
    else: decision='uncertain'; reason='insufficient or conflicting observed trajectories'
    return dict(decision=decision,reason=reason,evidence=evidence)
