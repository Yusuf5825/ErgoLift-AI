import _paths  # support direct execution and unittest discovery
import unittest
import numpy as np
from person_tracker import Observation, split_bouts, confirmed_bout, dense_pose, collect_result

class FakeTensor:
    def __init__(self,x): self.x=np.asarray(x)
    def cpu(self): return self
    def numpy(self): return self.x

class TrackerTests(unittest.TestCase):
    def obs(self,i,x=0):
        return Observation(i,np.array([x,0,x+100,200]),np.ones((17,3),np.float32),.9)
    def test_short_false_track(self):
        self.assertFalse(confirmed_bout([self.obs(i) for i in range(4)],30))
        self.assertFalse(confirmed_bout([self.obs(i) for i in range(15)],30))
        self.assertTrue(confirmed_bout([self.obs(i) for i in range(23)],30))
    def test_gaps_and_jumps(self):
        o=[self.obs(i) for i in range(20)]+[self.obs(i) for i in range(40,60)]+[self.obs(60,500)]
        self.assertEqual([len(b) for b in split_bouts(o,30)],[20,20,1])
    def test_missing_not_copied(self):
        k=dense_pose([self.obs(2)],5); self.assertTrue(np.isnan(k[0,:,:2]).all()); self.assertTrue((k[2]==1).all())
    def test_track_alignment(self):
        from types import SimpleNamespace as S
        kp=np.ones((2,17,3)); kp[1,:,:2]=2; kp[1,0,2]=.1
        r=S(boxes=S(id=FakeTensor([8,3]),xyxy=FakeTensor([[0,0,10,20],[10,0,20,20]]),conf=FakeTensor([.8,.9])),keypoints=S(data=FakeTensor(kp)))
        tracks={}; self.assertEqual(collect_result(r,0,tracks),2)
        self.assertEqual(tracks[8][0].keypoints[1,0],1); self.assertEqual(tracks[3][0].keypoints[1,0],2); self.assertTrue(np.isnan(tracks[3][0].keypoints[0,0]))
if __name__=='__main__': unittest.main()
