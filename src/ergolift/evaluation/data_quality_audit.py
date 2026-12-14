"""Screen data quality without predictions or automatic edits."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ergolift.paths import ROOT

def audit(root):
    root=Path(root); p=root/'data/processed'
    base=pd.read_csv(p/'unified_dataset.csv')
    if base.video_id.duplicated().any(): raise ValueError('Duplicate video IDs')
    for file, cols in [('action_detection_report.csv',['status','pose_path','start_frame','end_frame','detection_method','pose_model']),('feature_extraction_report.csv',['status','usable_coverage']),('resampled/resampling_report.csv',['status','coverage','knee_flexion_coverage'])]:
        path=p/file
        if not path.exists(): raise FileNotFoundError(path)
        df=pd.read_csv(path); cols=[c for c in cols if c in df]
        prefix={'action_detection_report.csv':'action','feature_extraction_report.csv':'feature','resampled/resampling_report.csv':'resample'}[file]
        base=base.merge(df[['video_id']+cols].rename(columns={c:prefix+'_'+c for c in cols}),on='video_id',how='left',validate='one_to_one')
    with np.load(p/'resampled/sequences.npz',allow_pickle=False) as z:
        names=list(z['feature_names'].astype(str)); X=z['X']; mask=z['mask'].astype(bool); ids=z['video_ids'].astype(str)
        if len(set(ids))!=len(ids): raise ValueError('Duplicate sequence IDs')
        lookup={v:i for i,v in enumerate(ids)}
        rows=[]
        for _,r in base.iterrows():
            d=r.to_dict(); flags=[]; i=lookup.get(str(r.video_id))
            for stage in ('action','feature','resample'):
                if r.get(stage+'_status')!='ok': flags.append(stage+'_not_ok')
            if i is None: flags.append('missing_sequence')
            else:
                x=np.where(mask[i]&np.isfinite(X[i]),X[i],np.nan)
                for name in ['knee_flexion','hip_flexion','trunk_inclination','hip_displacement','shoulder_displacement']:
                    a=x[:,names.index(name)]; a=a[np.isfinite(a)]
                    d[name+'_min']=float(a.min()) if len(a) else np.nan
                    d[name+'_max']=float(a.max()) if len(a) else np.nan
                    d[name+'_range']=float(np.ptp(a)) if len(a) else np.nan
                if mask[i].mean()<.9: flags.append('coverage_below_90pct')
                if mask[i,:,names.index('knee_flexion')].mean()<.8: flags.append('knee_coverage_below_80pct')
                if d['knee_flexion_max']<30 and r.label=='squat': flags.append('squat_low_knee_peak')
                if d['knee_flexion_max']<60 and r.label=='squat' and 'squat_low_knee_peak' not in flags: flags.append('squat_low_knee_peak')
                if d['hip_displacement_range']<.10 and d['trunk_inclination_range']<10: flags.append('low_motion')
                if d['knee_flexion_min']>60 or (x[0,names.index('knee_flexion')]>90 and d['hip_displacement_min']>-.08): flags.append('possible_ascent_only')
            d['flags']='; '.join(flags); d['flag_count']=len(flags); rows.append(d)
    out=pd.DataFrame(rows).sort_values(['flag_count','video_id'],ascending=[False,True]); dest=root/'results/data_quality'; dest.mkdir(parents=True,exist_ok=True); out.to_csv(dest/'audit.csv',index=False,encoding='utf-8-sig'); print('Audit:',len(out),'videos; flagged:',(out.flag_count>0).sum()); return out
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); audit(p.parse_args().root)
