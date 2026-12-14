"""Build a separate reviewed dataset. Run from project root; never writes V1."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import numpy as np
import pandas as pd
from feature_extractor_v2 import extract_features, FEATURE_NAMES
from preprocessing import LABEL_MAP

from ergolift.paths import ROOT


def read_reviews(audit_path, review_path, apply_label_changes=True):
    a = pd.read_csv(audit_path)
    r = pd.read_csv(review_path)
    if not a.video_id.is_unique or not r.video_id.is_unique or set(a.video_id) != set(r.video_id):
        raise ValueError('Audit and review IDs must match exactly and be unique')
    d = a.merge(r, on='video_id', validate='one_to_one').sort_values('video_id').reset_index(drop=True)
    if not d.decision.isin(['approve','review_action','review_label','review_pose','exclude_candidate','uncertain']).all():
        raise ValueError('Unknown review decision')
    if not d.label.isin(LABEL_MAP).all():
        raise ValueError('Unknown original label')
    for col in ['proposed_start_sec','proposed_end_sec']:
        d[col] = pd.to_numeric(d[col], errors='raise')
    if not np.isfinite(d[['proposed_start_sec','proposed_end_sec']]).all().all() or not ((d.proposed_start_sec>=0)&(d.proposed_end_sec>d.proposed_start_sec)).all():
        raise ValueError('Invalid proposed intervals')
    # Orijinal inceleme kararını sakla
    d["original_decision"] = d["decision"]

    # Varsayılan uncertain kararlarını düzelt
    d.loc[d["decision"] == "uncertain", "decision"] = "review_action"
    d['original_label'] = d.label
    eligible = d.proposed_label.isin(LABEL_MAP) & ~d.decision.isin(['uncertain','exclude_candidate'])
    if apply_label_changes:
        d.loc[eligible,'label'] = d.loc[eligible,'proposed_label']
    d['label_id'] = d.label.map(LABEL_MAP)
    d['label_changed'] = d.label.ne(d.original_label)
    d['review_pending'] = d.decision.isin(['uncertain','review_pose','exclude_candidate']) | d.proposed_label.eq('uncertain')
    d['pose_note'] = d.notes.fillna('').str.contains(r'pose|bilek|ayak|donuyor|ortasından',case=False,regex=True)
    return d


def resolve_pose(root, row):
    if pd.notna(row.action_pose_path):
        s = str(row.action_pose_path).replace('\\','/')
        p = root / 'data' / s.split('/data/',1)[1] if '/data/' in s else root / s
        if not p.is_file():
            raise FileNotFoundError(f'Selected V1 pose is missing: {p}')
        return p, str(row.action_pose_model)
    p = root / 'data/processed/poses' / f'{row.video_id}.npz'
    if not p.is_file():
        raise FileNotFoundError(p)
    return p, 'yolo26n'


def make_action(root, row):
    path, model = resolve_pose(root, row)
    with np.load(path,allow_pickle=False) as p:
        k, t, fps = p['keypoints'], p['timestamps'], float(p['fps'])
    if not np.isfinite(fps) or fps<=0 or len(k)!=len(t) or len(k)<3 or not np.isfinite(t).all() or (np.diff(t)<=0).any():
        raise ValueError('Invalid cached pose or timestamps')
    # The review GUI writes frame / video FPS, not sidecar elapsed time.
    # Map back to frame indices; use real pose timestamps for derivatives.
    start, end = float(row.proposed_start_sec), float(row.proposed_end_sec)
    a, b = int(round(start*fps)), int(round(end*fps))
    if not 0<=a<b<len(k) or b-a<2:
        raise ValueError(f'Review bounds outside pose: {a}:{b}, n={len(k)}, fps={fps}')
    return dict(pose_path=str(path),pose_model=model,start_frame=a,end_frame=b,
                start_sec=float(t[a]),end_sec=float(t[b]),review_fps=fps,
                detection_method='manual_review',status='ok')


def run_script(root, script, *args):
    subprocess.run([sys.executable,'-u',str(root/'src'/script),*map(str,args)],cwd=root,check=True)


def preserve_split(meta, old):
    if not old.video_id.is_unique or old.groupby('subject_id').split.nunique().max()!=1 or not old.split.isin(['train','val','test']).all():
        raise ValueError('Invalid original split')
    mapping = old.drop_duplicates('subject_id').set_index('subject_id').split
    out = meta.copy(); out['split'] = out.subject_id.map(mapping)
    if out.split.isna().any(): raise ValueError('New participant has no V1 split')
    matched = out.merge(old[['video_id','split','subject_id']],on='video_id',suffixes=('','_v1'))
    if not (matched.split==matched.split_v1).all() or not (matched.subject_id==matched.subject_id_v1).all():
        raise ValueError('V1 membership changed')
    if set(out.split)!= {'train','val','test'}: raise ValueError('Missing split')
    return out


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=ROOT)
    p.add_argument('--name',default='dataset_v2')
    p.add_argument('--keep-original-labels',action='store_true',help='Sensitivity experiment: only change time intervals')
    p.add_argument('--plan-only',action='store_true')
    args=p.parse_args(); root=args.root.resolve()
    if not args.name.startswith('dataset_v2') or Path(args.name).name!=args.name: raise ValueError('Use a new dataset_v2* folder name')
    qa=root/'results/data_quality'; dest=root/'data'/args.name
    d=read_reviews(qa/'audit.csv',qa/'review_decisions.csv',not args.keep_original_labels)
    print(d.decision.value_counts().to_string()); print('Label changes:',d.loc[d.label_changed,['video_id','original_label','label']].to_string(index=False)); print('Pending quality decisions:',int(d.review_pending.sum()))
    if args.plan_only: return
    if dest.exists(): raise FileExistsError(f'{dest} already exists; use a new --name. No overwrite.')
    old=pd.read_csv(root/'data/splits/split_manifest.csv')
    dest.mkdir(parents=True); (dest/'provenance').mkdir()
    for path in [qa/'audit.csv',qa/'review_decisions.csv',root/'data/splits/split_manifest.csv']:
        shutil.copy2(path,dest/'provenance'/path.name)
    d.to_csv(dest/'review_manifest.csv',index=False)
    meta_cols=['video_id','video','video_path','subject_id','camera_type','session','label','source','label_method','label_id']
    u=d[meta_cols].copy(); u['action_start']=d.proposed_start_sec; u['action_end']=d.proposed_end_sec
    u.loc[d.label_changed,'label_method']='manual_quality_review'; u.to_csv(dest/'unified_dataset.csv',index=False)
    rows=[]
    for _,r in d.iterrows():
        meta={c:r[c] for c in meta_cols}
        try:
            if r.decision=='exclude_candidate': raise ValueError('Manual exclusion candidate; held out pending review')
            row={**meta,**make_action(root,r)}
        except Exception as e:
            row={**meta,'status':'error','error':str(e)}
        rows.append(row)
    actions=pd.DataFrame(rows); actions.to_csv(dest/'action_detection_report.csv',index=False)
    run_script(root,'feature_extractor_v2.py','--input',dest/'action_detection_report.csv','--output',dest/'features')
    run_script(root,'preprocessing.py','--input',dest/'feature_extraction_report.csv','--output',dest/'resampled','--steps',60)
    meta=pd.read_csv(dest/'resampled/metadata.csv'); split=preserve_split(meta,old)
    (dest/'splits').mkdir(); split.to_csv(dest/'splits/split_manifest.csv',index=False)
    for s in ['train','val','test']: split[split.split==s].to_csv(dest/'splits'/f'{s}.csv',index=False)
    run_script(root,'normalization.py','--input',dest/'resampled','--splits',dest/'splits','--output',dest/'normalized')
    report=pd.read_csv(dest/'resampled/resampling_report.csv'); quality=d[['video_id','decision','review_pending','pose_note','original_label','label_changed','resample_coverage','resample_knee_flexion_coverage']].merge(report,on='video_id',validate='one_to_one')
    quality['coverage_delta']=quality.coverage-quality.resample_coverage
    quality['needs_quality_check']=quality.review_pending|quality.pose_note|quality.status.ne('ok')|quality.coverage.lt(.90)|quality.knee_flexion_coverage.lt(.80)
    quality.to_csv(dest/'quality_comparison.csv',index=False)
    print(pd.crosstab(split.split,split.label)); print('New usable videos:',sorted(set(split.video_id)-set(old.video_id))); print('Lost videos:',sorted(set(old.video_id)-set(split.video_id)))
    (dest/'build_summary.json').write_text(json.dumps({'reviewed':len(d),'usable':len(meta),'label_changes':int(d.label_changed.sum()),'pending_quality':int(quality.needs_quality_check.sum()),'split_counts':split.split.value_counts().to_dict()},indent=2),encoding='utf-8')
    print('V2 saved:',dest)

if __name__=='__main__': main()
