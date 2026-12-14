import _paths  # support direct execution and unittest discovery
import unittest,numpy as np
from action_verifier_v6 import verify
from object_tracker_v6 import ObjectTracker
class Tests(unittest.TestCase):
    def scenario(self,direction):
        k=np.zeros((30,17,3)); k[:,:,2]=1; k[:,[5,6],1]=100; k[:,[11,12],1]=200
        obs=[]
        for f in range(0,30,3):
            y=200-direction*f*3; b=np.array([20,y-20,60,y+20]); k[f,[9,10],:2]=[40,y]; obs.append((f,b,.9))
        return verify(dict(start_frame=0,end_frame=29,peak_frame=12),k,{1:obs},30)['decision']
    def test_up(self): self.assertEqual(self.scenario(1),'lift_supported')
    def test_down(self): self.assertEqual(self.scenario(-1),'lowering_supported')
    def test_static(self): self.assertEqual(self.scenario(0),'uncertain')
    def test_tracker(self):
        t=ObjectTracker(30); t.update(0,[(np.array([0,0,40,40]),.8)]); t.update(6,[(np.array([0,10,40,50]),.8)]); self.assertEqual(len(t.tracks),1)
if __name__=='__main__': unittest.main()
