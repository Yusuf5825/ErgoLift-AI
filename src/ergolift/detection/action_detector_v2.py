"""Single-person, offline multi-cycle segmentation; no class-specific thresholds."""
import numpy as np
import pandas as pd
from action_detector import calculate_motion_signals


def segment_actions(keypoints, timestamps, min_duration=.65, rest_seconds=.45):
    t=np.asarray(timestamps,float)
    if len(t)<10 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid or short timeline')
    fps=1/np.median(np.diff(t))
    sig=calculate_motion_signals(keypoints)
    # Torso geometry avoids relying on missing ankle points.
    sig['trunk_angle']/=90
    # Interpolate only short bounded gaps, then smooth without extending missing runs.
    for c in sig:
        x=sig[c].to_numpy().copy(); good=np.flatnonzero(np.isfinite(x))
        for a,b in zip(good[:-1],good[1:]):
            if b-a>1 and t[b]-t[a]<=.22: x[a:b+1]=np.interp(t[a:b+1],t[[a,b]],x[[a,b]])
        sm=pd.Series(x).rolling(max(3,round(.15*fps)),center=True,min_periods=1).median().to_numpy()
        sm = np.array(sm, dtype=float, copy=True)
        sm[~np.isfinite(x)] = np.nan
        sig[c] = sm
    a=sig.to_numpy(); valid=np.isfinite(a[:,:3]).all(1)
    # Find first stable near-upright window; no fabricated standing baseline.
    rest=max(3,round(rest_seconds*fps)); start_base=None
    for i in range(len(t)-rest+1):
        w=a[i:i+rest,:3]
        if np.isfinite(w).all() and np.median(w[:,2])<.39 and np.ptp(w[:,0])<.10 and np.ptp(w[:,1])<.10 and np.ptp(w[:,2])<.10:
            start_base=i; break
    if start_base is None:
        return [],np.full(len(t),np.nan),['No stable upright baseline; record standing before lifting.']
    warnings=[]
    if start_base>rest: warnings.append('Early frames omitted before reliable standing baseline; first cycle may be incomplete.')
    baseline=np.nanmedian(a[start_base:start_base+rest,:3],axis=0)
    scores=np.full(len(t),np.nan); events=[]; active=False; onset=None; low=None; peak=None; peakval=0.; missing=None
    high=.12; low_thr=.065; sustain=.15
    for i in range(start_base+rest,len(t)):
        if not valid[i]:
            onset=None; low=None
            if missing is None: missing=i
            if active and t[i]-t[missing]>.30:
                warnings.append(f'Incomplete cycle at {t[begin]:.2f}s: pose gap.'); active=False
            continue
        missing=None
        d=a[i,:3]-baseline
        # Downward body motion and increased forward inclination only.
        score=.35*max(0,d[0])+.40*max(0,d[1])+.25*max(0,d[2])
        scores[i]=score
        if not active:
            if score>=high:
                if onset is None: onset=i
                if t[i]-t[onset]>=sustain:
                    active=True; begin=onset
                    while begin>start_base+rest and np.isfinite(scores[begin-1]) and scores[begin-1]>low_thr: begin-=1
                    begin=max(start_base,begin-round(.12*fps)); peak=i; peakval=score; low=None; onset=None
            else:
                onset=None
                if score<low_thr: baseline=.98*baseline+.02*a[i,:3]
        else:
            if score>peakval: peakval=score; peak=i
            if score<=low_thr:
                if low is None: low=i
                if t[i]-t[low]>=rest_seconds:
                    end=min(i,low+round(.12*fps))
                    if t[end]-t[begin]>=min_duration and peakval>=.20:
                        events.append(dict(start_frame=int(begin),end_frame=int(end),peak_frame=int(peak),start_sec=float(t[begin]),end_sec=float(t[end]),peak_score=float(peakval)))
                    else: warnings.append(f'Short or weak motion ignored near {t[begin]:.2f}s.')
                    active=False; onset=None; low=None
                    baseline=np.median(a[max(0,i-rest+1):i+1,:3],axis=0)
                    if not np.isfinite(baseline).all(): baseline=a[i,:3].copy()
            else: low=None
    if active: warnings.append(f'Incomplete cycle near {t[begin]:.2f}s: no confirmed return to upright before end.')
    return events,scores,warnings
