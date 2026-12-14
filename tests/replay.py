"""Read-only reference and regression checks. Requires the private research bundle."""
from pathlib import Path
import sys, json, io, zipfile, os
root=Path(sys.argv[1]).resolve() if len(sys.argv)>1 else Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'src'))
import torch
torch.set_num_threads(1)
import model_benchmark as mb
from checkpoint_audit import audit
from analysis_library import Library, identity
from benchmark_report import pdf_report,data_zip
v,t,p=mb.read_data()
assert len(mb.plan(v,t))==12 and len(mb.plan(v,t,True))==60
print(torch.cuda.is_available(),flush=True); a=audit(t,p,True,'cuda')
bad=[r for r in a['rows'] if r['status']!='verified' or r['replay_status']!='matched']
print(a['metadata'],len(bad),flush=True)
assert not bad, bad[:1]
print(sum(r['matched_labels'] for r in a['rows']),max(r['max_probability_delta'] for r in a['rows']),flush=True)
lib=Library(root/'results/video_library')
assert lib.entries()
key,_=lib.entries()[0]
full,meta,path=lib.load(key)
print('archive',path.exists(),identity(meta['sha256'],meta['settings'],root)==key,flush=True)
for all_seeds in (False,True):
 video=mb.compare(full,mb.plan(v,t,all_seeds))
 print('benchmark',video['checkpoints'],video['event_count'],len(video['rows']),len(video['errors']),flush=True)
 assert not video['errors'],video['errors'][:1]
 assert len(video['rows'])==video['event_count']*video['checkpoints']>0
 if len(sys.argv)>2:
  Path(sys.argv[2]+str(all_seeds)+'.json').write_text(json.dumps([{k:x for k,x in r.items() if k!='median_ms'} for r in video['rows']],sort_keys=True))
for data in (None,video):
 pdf=pdf_report(v,t,p,data,'sample',a)
 assert pdf.startswith(b'%PDF') and pdf.rstrip().endswith(b'%%EOF')
 z=zipfile.ZipFile(io.BytesIO(data_zip(data,a)))
 assert z.testzip() is None
 print('pdf/zip',len(pdf),len(z.namelist()),flush=True)
