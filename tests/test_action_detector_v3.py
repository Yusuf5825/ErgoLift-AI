import _paths  # support direct execution and unittest discovery
import numpy as np
from action_detector_v3 import segment_actions

def synthetic(cycles=2, truncated=False, placement=False):
    period=5 if placement else 3
    t=np.arange(0,1+cycles*period,1/30); k=np.zeros((len(t),17,3)); k[:,:,2]=0
    for i,v in enumerate(t):
        phase=(v-1)%period; d=0 if v<1 or phase>=2 else np.sin(np.pi*phase/2)**2
        arm=0 if not placement or v<1 or not 1.5<phase<3.6 else np.sin(np.pi*(phase-1.5)/2.1)**2
        for s,h,w,x in [(5,11,9,100),(6,12,10,120)]:
            k[i,h]=[x,200+40*d,1]; k[i,s]=[x+35*d,100+65*d,1]; k[i,w]=[x+35*d+70*arm,160+65*d-55*arm,1]
    if truncated: return k[:60],t[:60]
    return k,t
if __name__=='__main__':
    for n in (1,2,3):
        e,_,w=segment_actions(*synthetic(n)); print(n,e,w); assert len(e)==n
    e,_,_=segment_actions(*synthetic(1,True)); assert not e
    k,t=synthetic(1); k[:]=k[0]; assert not segment_actions(k,t)[0]
    e,_,_=segment_actions(*synthetic(2,placement=True)); print('placement',e); assert len(e)==2 and all(x['end_sec']-x['core_end_sec']>.5 for x in e)
    assert e[0]['end_sec']<e[1]['start_sec']
    print('PASS')
