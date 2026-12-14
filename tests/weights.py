"""Local, offline load check. Use trusted artifacts only."""
import _paths
import os
os.environ['YOLO_AUTOINSTALL']='false'
os.environ['YOLO_OFFLINE']='true'
from inference_pipeline_v4 import Pipeline
from object_detector_v6 import Detector
from ultralytics.utils import SETTINGS
from pathlib import Path
from ultralytics.utils.checks import check_yaml
assert Path(check_yaml('bytetrack.yaml')).is_file()
for model in ('yolo26n-pose.pt','yolo26m-pose.pt'):
    assert Path(model).is_file()
    pipe=Pipeline(device='cpu',weights=model)
    assert pipe.pose.task=='pose'
    print(model,'OK',flush=True)
assert Path('yolov8s-worldv2.pt').is_file()
assert (Path(SETTINGS['weights_dir'])/'clip/ViT-B-32.pt').is_file()
detector=Detector(device='cpu')
print('YOLO-World and CLIP OK')
