"""Open vocabulary object detections at sampled video frames."""
import numpy as np
DEFAULT_CLASSES=['cardboard box','plastic crate','package','storage container','bag','suitcase','basket','bucket']
class Detector:
    def __init__(self,device='cuda',weights='yolov8s-worldv2.pt',classes=None):
        from ultralytics import YOLOWorld
        self.model=YOLOWorld(weights); self.model.set_classes(classes or DEFAULT_CLASSES); self.device=device
    def predict(self,frame):
        r=self.model.predict(frame,device=self.device,imgsz=640,conf=.15,iou=.45,agnostic_nms=True,verbose=False)[0]
        return [(b.astype(float),float(c)) for b,c in zip(r.boxes.xyxy.cpu().numpy(),r.boxes.conf.cpu().numpy()) if np.isfinite(b).all() and np.all(b[2:]>b[:2])]
