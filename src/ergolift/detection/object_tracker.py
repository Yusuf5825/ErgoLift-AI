import numpy as np
from scipy.optimize import linear_sum_assignment
class ObjectTracker:
    """Class-agnostic geometric association with a short gap limit; IDs are local."""
    def __init__(self,fps): self.fps=fps; self.tracks={}; self.next_id=1
    def update(self,f,detections):
        active=[i for i,v in self.tracks.items() if (f-v[-1][0])/self.fps<=.65]
        cost=np.full((len(active),len(detections)),1e6)
        for j,i in enumerate(active):
            a=self.tracks[i][-1][1]; ac=(a[:2]+a[2:])/2; size=np.linalg.norm(a[2:]-a[:2])
            for k,(b,c) in enumerate(detections):
                bc=(b[:2]+b[2:])/2; bs=np.linalg.norm(b[2:]-b[:2]); d=np.linalg.norm(ac-bc)/max(size,bs,1)
                if d<.85 and .45<bs/max(size,1)<2.2: cost[j,k]=d+.2*abs(np.log(bs/size))
        used=set()
        if cost.size:
            rr,cc=linear_sum_assignment(cost)
            for j,k in zip(rr,cc):
                if cost[j,k]<1e5:
                    b,c=detections[k]; self.tracks[active[j]].append((f,b,c)); used.add(k)
        for k,(b,c) in enumerate(detections):
            if k not in used: self.tracks[self.next_id]=[(f,b,c)]; self.next_id+=1
