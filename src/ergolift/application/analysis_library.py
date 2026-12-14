"""Local content-addressed video library. No pickle, no network."""
import hashlib,json,os,shutil,tempfile
from pathlib import Path
import numpy as np
from ergolift.application.sync_player import clean

def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''): h.update(b)
    return h.hexdigest()

def identity(source,settings,root):
    root=Path(root); h=hashlib.sha256(); h.update(json.dumps(settings,sort_keys=True).encode())
    # Exclude UI changes, include inference dependencies and model/config assets.
    names=['inference_pipeline_v3.py','inference_pipeline_v4.py','person_tracker.py','action_detector_v3.py','feature_extractor_v2.py','preprocessing.py','normalization.py','models/gru_attention.py','adaptive_detection.py','inference_pipeline_adaptive.py','object_detector_v6.py','object_tracker_v6.py','action_verifier_v6.py','action_verifier_v61.py','inference_pipeline_v61.py']
    paths=[root/'src'/n for n in names]+[root/'config/action_v3_optimized.json',root/'data/dataset_v2/normalized/scaler.npz',root/'results/dataset_v2/multi_seed/ablation/angles_only/seed_7/best.pt',root/settings['weights'],root/'yolov8s-worldv2.pt']
    for p in paths:
        h.update(str(p.relative_to(root)).encode()); h.update((digest(p) if p.is_file() else 'missing').encode())
    return hashlib.sha256((source+h.hexdigest()).encode()).hexdigest()

def atomic_json(path,data):
    path=Path(path); fd,tmp=tempfile.mkstemp(dir=path.parent,suffix='.tmp')
    try:
        with os.fdopen(fd,'w',encoding='utf-8') as f: json.dump(clean(data),f,ensure_ascii=False,allow_nan=False,separators=(',',':'))
        os.replace(tmp,path)
    finally:
        Path(tmp).unlink(missing_ok=True)

class Library:
    def __init__(self,base): self.base=Path(base); self.base.mkdir(parents=True,exist_ok=True)
    def entries(self):
        out=[]
        for p in self.base.glob('*/meta.json'):
            try:
                m=json.loads(p.read_text(encoding='utf-8'))
                if (p.parent/'analysis.json').is_file() and (p.parent/m['source']).is_file(): out.append((p.parent.name,m))
            except (OSError,ValueError,KeyError): pass
        return sorted(out,key=lambda x:x[1]['created'],reverse=True)
    def save(self,key,source,name,settings,report,source_hash):
        import datetime
        d=self.base/key; d.mkdir(exist_ok=True); source=Path(source); dest=d/('source'+source.suffix.lower())
        if not dest.exists():
            tmp=d/'source.tmp'; shutil.copyfile(source,tmp); os.replace(tmp,dest)
        atomic_json(d/'analysis.json',report)
        atomic_json(d/'meta.json',dict(name=name,source=dest.name,settings=settings,sha256=source_hash,created=datetime.datetime.now().isoformat(timespec='seconds')))
        return d
    def load(self,key):
        d=self.base/key; m=json.loads((d/'meta.json').read_text(encoding='utf-8')); r=json.loads((d/'analysis.json').read_text(encoding='utf-8'))
        r['people']={int(k):v for k,v in r['people'].items()}
        for p in r['people'].values():
            for k in ('keypoints','timestamps','score'): p[k]=np.asarray(p[k],dtype=float)
        return r,m,d/m['source']
