import numpy as np
from scipy.optimize import linear_sum_assignment

class ObjectTracker:
    def __init__(self,fps):
        self.fps=fps; self.tracks={}; self.next_id=1
    def update(self,f,detections):
        active=[i for i,v in self.tracks.items() if 0<(f-v[-1][0])/self.fps<=.65]
        cost=np.full((len(active),len(detections)),1e6)
        for j,i in enumerate(active):
            v=self.tracks[i]; last,a,_=v[-1]; a=np.asarray(a); ac=(a[:2]+a[2:])/2; size=np.linalg.norm(a[2:]-a[:2]); pred=ac.copy()
            if len(v)>1:
                prev,b,_=v[-2]; b=np.asarray(b); vel=(ac-(b[:2]+b[2:])/2)/max(1,last-prev)
                shift=vel*(f-last); pred+=shift*min(1,1.5*size/max(np.linalg.norm(shift),1))
            for k,(b,c) in enumerate(detections):
                b=np.asarray(b); bc=(b[:2]+b[2:])/2; bs=np.linalg.norm(b[2:]-b[:2]); scale=max(size,bs,1)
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
