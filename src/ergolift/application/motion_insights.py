"""Descriptive observed activity statistics; no ergonomic risk inference."""
import math
import numpy as np

NAMES={'squat':'Squat','semi_squat':'Semi-squat','stoop':'Stoop'}
ANGLE_NAMES=['Diz fleksiyonu','Kalça fleksiyonu','Gövde eğimi','Uyluk eğimi']

def summarize(full):
    duration=float(full['frames'])/float(full['fps'])
    events=[]
    for tid,p in full['people'].items():
        for e in p['events']:
            if e.get('object_verification',{}).get('decision')!='lift_supported': continue
            a,b=float(e['start_sec']),float(e['end_sec'])
            if not math.isfinite(a+b) or b<a: continue
            a,b=max(0,min(duration,a)),max(0,min(duration,b))
            if b<a: continue
            name='Teknik belirsiz' if e.get('technique_ambiguous') else NAMES.get(e.get('prediction'),'Teknik belirsiz')
            row={'Takip ID':tid,'Teknik':name,'Başlangıç (sn)':round(a,2),'Bitiş (sn)':round(b,2),'Hareket süresi (sn)':round(b-a,2)}
            angles=np.asarray(e.get('angles',[]),dtype=float)
            for j,label in enumerate(ANGLE_NAMES):
                vals=angles[:,j] if angles.ndim==2 and angles.shape[1]>j else np.array([])
                vals=vals[np.isfinite(vals)]
                row['En yüksek '+label.lower()+' (°)']=round(float(vals.max()),1) if vals.size else None
            events.append((a,b,row))
    events.sort(key=lambda t:t[0]); merged=[]
    for a,b,_ in events:
        if merged and a<=merged[-1][1]: merged[-1][1]=max(merged[-1][1],b)
        else: merged.append([a,b])
    lengths=[b-a for a,b,_ in events]; active=sum(b-a for a,b in merged)
    return dict(count=len(events),duration=duration,rate=len(events)*60/duration if duration>0 else 0,mean=float(np.mean(lengths)) if lengths else None,active=active,share=100*active/duration if duration>0 else 0,rows=[r for _,_,r in events])
