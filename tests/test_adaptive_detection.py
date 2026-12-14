import _paths  # support direct execution and unittest discovery
import unittest
import numpy as np
from adaptive_detection import regions,merge,VisualTracker,AdaptiveDetector

class Tests(unittest.TestCase):
    def test_roi_bounds(self):
        k=np.zeros((17,3)); k[:,:2]=[30,40]; k[:,2]=.9; k[11:,:2]=[60,150]
        r=regions(k,200,200); self.assertTrue(r)
        self.assertTrue(all(0<=a<c<=200 and 0<=b<d<=200 for a,b,c,d in r))
    def test_missing(self): self.assertEqual(regions(np.zeros((17,3)),200,200),[])
    def test_merge(self):
        self.assertEqual(len(merge([(np.array([0,0,30,30]),.8),(np.array([1,1,31,31]),.6),(np.array([40,0,70,30]),.5)])),2)
    def test_no_fake_observation(self):
        t=VisualTracker(30); frame=np.zeros((100,100,3),np.uint8)
        t.update_visual(0,[(np.array([10.,10.,40.,40.]),.9)],frame)
        t.update_visual(3,[],frame); self.assertEqual(len(t.tracks[1]),1)
        t.update_visual(6,[(np.array([12.,12.,42.,42.]),.8)],frame)
        self.assertEqual([x[0] for x in t.tracks[1]],[0,6])
    def test_roi_mapping(self):
        d=AdaptiveDetector.__new__(AdaptiveDetector)
        d.detect=lambda frame,imgsz,conf: [] if imgsz==960 else [(np.array([5.,5.,15.,15.]),.8)]
        k=np.zeros((17,3)); k[:,:2]=[100,100]; k[:,2]=1; k[11:,:2]=[100,140]
        r=regions(k,300,300); result=d.predict(np.zeros((300,300,3),np.uint8),[k]); self.assertTrue(result)
        self.assertTrue(any(np.allclose(b,np.array([5,5,15,15])+np.array([a,c,a,c])) for b,_ in result for a,c,_,_ in r))
if __name__=='__main__': unittest.main()
