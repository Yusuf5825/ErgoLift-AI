import _paths  # support direct execution and unittest discovery
import numpy as np
from action_detector_v2 import segment_actions

def synthetic(cycles=2, truncated=False):
    t=np.arange(0,1+cycles*3,1/30); k=np.zeros((len(t),17,3)); k[:,:,2]=0
    for i,v in enumerate(t):
        phase=(v-1)%3; d=0 if v<1 or phase>=2 else np.sin(np.pi*phase/2)**2
        for s,h,x in [(5,11,100),(6,12,120)]:
            k[i,h]=[x,200+40*d,1]; k[i,s]=[x+35*d,100+65*d,1]
    if truncated: return k[:int(2*30)],t[:int(2*30)]
    return k,t
if __name__=='__main__':
    for n in [1,2,3]:
        e,_,w=segment_actions(*synthetic(n)); print(n,e,w); assert len(e)==n
    e,_,_=segment_actions(*synthetic(1,True)); assert not e
    k,t=synthetic(1); k[:]=k[0]; assert not segment_actions(k,t)[0]
    print('PASS: 1/2/3 cycles, incomplete cycle, standing only')
