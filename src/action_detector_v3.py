"""Offline single-person movement candidate segmentation, not object detection."""
from dataclasses import dataclass, asdict
import numpy as np
import pandas as pd
from action_detector import get_joint_center

@dataclass(frozen=True)
class Settings:
    start_threshold: float = .12
    end_threshold: float = .065
    min_peak: float = .20
    onset_seconds: float = .15
    rest_seconds: float = .35
    min_duration: float = .65
    baseline_seconds: float = .65
    smooth_seconds: float = .15
    padding: float = .12
    max_pose_gap: float = .30
    post_seconds: float = 3.0
    arm_threshold: float = .22
    arm_speed: float = .35
    final_rest: float = .30
    post_grace: float = .35


def prepare(keypoints, timestamps, cfg=Settings()):
    k=np.asarray(keypoints,float); t=np.asarray(timestamps,float)
    if k.shape != (len(t),17,3) or len(t)<10 or not np.isfinite(t).all() or np.any(np.diff(t)<=0):
        raise ValueError('Invalid pose shape or timeline')
    fps=1/np.median(np.diff(t))
    shoulder=get_joint_center(k,[5,6]); hip=get_joint_center(k,[11,12]); wrist=get_joint_center(k,[9,10])
    torso=shoulder-hip; lengths=np.linalg.norm(torso,axis=1)
    scale=np.nanmedian(lengths)
    if not np.isfinite(scale) or scale<=1e-6: raise ValueError('Invalid torso scale')
    raw=np.column_stack([hip[:,1]/scale,shoulder[:,1]/scale,np.arctan2(abs(torso[:,0]),-torso[:,1])/(np.pi/2),(wrist-shoulder)/scale])
    a=np.empty_like(raw)
    for j in range(raw.shape[1]):
        x=raw[:,j].copy(); good=np.flatnonzero(np.isfinite(x))
        for l,r in zip(good[:-1],good[1:]):
            if r-l>1 and t[r]-t[l]<=.22: x[l:r+1]=np.interp(t[l:r+1],t[[l,r]],x[[l,r]])
        sm=pd.Series(x).rolling(max(3,round(cfg.smooth_seconds*fps)),center=True,min_periods=1).median().to_numpy(copy=True)
        sm[~np.isfinite(x)]=np.nan; a[:,j]=sm
    speed=np.full(len(t),np.nan); speed[1:]=np.linalg.norm(np.diff(a[:,3:5],axis=0),axis=1)/np.diff(t)
    speed=pd.Series(speed).rolling(max(3,round(.2*fps)),center=True,min_periods=1).median().to_numpy(copy=True)
    return t,a,speed


def detect_prepared(prepared, cfg=Settings()):
    t,a,arm_speed=prepared; n=len(t); fps=1/np.median(np.diff(t)); valid=np.isfinite(a[:,:3]).all(1)
    score=np.full(n,np.nan); warnings=[]; cores=[]
    # Choose the least bent valid early posture, without searching past a completed lift.
    early=np.flatnonzero(valid & (t<=t[0]+cfg.baseline_seconds))
    if len(early)<3: return [],score,['Insufficient early pose for baseline.']
    posture=.35*a[:,0]+.40*a[:,1]+.25*a[:,2]
    order=early[np.argsort(posture[early])]; best=order[:max(3,int(np.ceil(len(order)*.25)))]
    baseline=np.median(a[best,:3],axis=0)
    if baseline[2]>.43: return [],score,['Starts bent; full descent cannot be confirmed.']
    arm_rows=best[np.isfinite(a[best,3:5]).all(1)]
    arm_base=np.median(a[arm_rows,3:5],axis=0) if len(arm_rows) else np.full(2,np.nan)
    active=False; onset=low=missing=None; begin=peak=0; peakval=0.; incomplete=False
    def add_core(end):
        if peakval>=cfg.min_peak and t[end]-t[begin]>=cfg.min_duration:
            cores.append((begin,end,peak,peakval))
        else: warnings.append(f'Weak/short movement ignored at {t[begin]:.2f}s.')
    for i in range(n):
        if not valid[i]:
            onset=low=None
            if missing is None: missing=i
            if active and t[i]-t[missing]>cfg.max_pose_gap:
                warnings.append(f'Incomplete movement at {t[begin]:.2f}s: pose gap.'); active=False
            continue
        if missing is not None and active and t[i]-t[missing]>cfg.max_pose_gap:
            warnings.append(f'Incomplete movement at {t[begin]:.2f}s: pose gap.'); active=False
        missing=None
        d=np.maximum(a[i,:3]-baseline,0); s=float(d@np.array([.35,.40,.25])); score[i]=s
        if not active:
            if s>=cfg.start_threshold:
                if onset is None: onset=i
                if t[i]-t[onset]>=cfg.onset_seconds:
                    begin=onset
                    while begin>0 and np.isfinite(score[begin-1]) and score[begin-1]>cfg.end_threshold: begin-=1
                    begin=max(0,begin-round(cfg.padding*fps)); peak=i; peakval=s; active=True; onset=low=None
            else: onset=None
        else:
            if s>peakval: peak=i; peakval=s
            if s<=cfg.end_threshold:
                if low is None: low=i
                if t[i]-t[low]>=cfg.rest_seconds:
                    add_core(low); active=False; low=None
            else: low=None
    if active:
        if low is not None and t[-1]-t[low]>=.10:
            add_core(n-1); warnings.append('Return visible but final rest shortened by video end.')
        else:
            warnings.append(f'Incomplete movement at {t[begin]:.2f}s: no confirmed return.'); incomplete=True
    arm_dist=np.linalg.norm(a[:,3:5]-arm_base,axis=1)
    arm_busy=(arm_dist>cfg.arm_threshold)|(arm_speed>cfg.arm_speed)
    events=[]
    for j,(b,e,p,pk) in enumerate(cores):
        # Never extend into the next independent full-depth descent. No forced fixed tail.
        upper=cores[j+1][0]-1 if j+1<len(cores) else n-1
        if incomplete and begin>e: upper=min(upper,begin-1)
        upper=min(upper,int(np.searchsorted(t,t[e]+cfg.post_seconds,side='right')-1))
        upper=max(e,upper); last=e; quiet=None; observed=False; missing_start=None
        for i in range(e,upper+1):
            if not valid[i]:
                if missing_start is None: missing_start=i
                if t[i]-t[missing_start]>cfg.max_pose_gap: break
                continue
            missing_start=None
            body_busy=np.isfinite(score[i]) and score[i]>cfg.end_threshold
            arm_known=np.isfinite(arm_dist[i]) or np.isfinite(arm_speed[i])
            observed|=bool(arm_known)
            if body_busy or (arm_known and arm_busy[i]): last=i; quiet=None
            else:
                if quiet is None: quiet=i
                if t[i]-t[quiet]>=cfg.final_rest and t[i]-t[e]>=cfg.post_grace: break
        end=min(upper,last+round(cfg.padding*fps))
        if not observed: warnings.append(f'No wrist evidence near {t[e]:.2f}s; body-only end.')
        if last==upper and upper>e: warnings.append(f'Post-lift tail bounded at {t[end]:.2f}s; check possible incomplete placement.')
        events.append(dict(start_frame=int(b),end_frame=int(end),peak_frame=int(p),start_sec=float(t[b]),end_sec=float(t[end]),peak_score=float(pk),core_end_sec=float(t[e])))
    return events,score,warnings


def segment_actions(keypoints,timestamps,settings=None):
    cfg=settings or Settings()
    return detect_prepared(prepare(keypoints,timestamps,cfg),cfg)
