"""Blind development-video inference; no planned labels or manual timestamps read."""
import argparse, csv, json, time, hashlib
from pathlib import Path
import numpy as np
from inference_pipeline_v3 import Pipeline, public_report, ROOT, CONFIG, EXPECTED_HASH

EXT={'.mp4','.avi','.mov','.mkv'}

def discover(root):
    return sorted(p for p in root.rglob('*') if p.is_file() and p.suffix.lower() in EXT and not any(x in {'_pending','independent_test','multi_person'} for x in p.relative_to(root).parts) and '.partial.' not in p.name)

def write_csv(path, rows, columns):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=columns,extrasaction='ignore'); w.writeheader(); w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=ROOT/'data/demo_validation/development'); p.add_argument('--output',type=Path,default=ROOT/'results/demo_v2_audit'); p.add_argument('--device',default='cuda'); p.add_argument('--weights',default='yolo26n-pose.pt'); p.add_argument('--plan-only',action='store_true'); a=p.parse_args()
    if not a.input.is_dir(): p.error(f'Input folder missing: {a.input}')
    if any(x in {'independent_test','multi_person','_pending'} for x in a.input.resolve().parts): p.error('Use development videos only')
    videos=discover(a.input)
    for v in videos: print(v.relative_to(a.input))
    print(f'{len(videos)} development videos')
    if not videos: p.error('No saved videos found')
    if a.plan_only: return
    pipeline=Pipeline(a.device,a.weights)
    out=a.output/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    (out/'run_config.json').write_text(json.dumps({'detector_config':json.loads(CONFIG.read_text()),'classifier_sha256':EXPECTED_HASH,'weights':a.weights,'device':a.device,'input':str(a.input.resolve()),'verification':'pose_only_unverified'},indent=2),encoding='utf-8')
    rows=[]; events=[]
    for i,v in enumerate(videos,1):
        rel=v.relative_to(a.input).as_posix(); key=f'{i:03d}_{v.stem}'; print(f'[{i}/{len(videos)}] {rel}',flush=True)
        row={'video':rel,'report_id':key}; folder=out/key; folder.mkdir()
        try:
            r=pipeline.analyze(v,lambda f: print(f'\rPose: {f:.0%}',end='',flush=True),pose_output=folder/'poses.npz'); print()
            np.savez_compressed(folder/'signals.npz',timestamps=r['timestamps'],score=r['score'])
            report=public_report(r); report['video']=rel
            (folder/'report.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
            row.update(status='ok',pose_seconds=r['pose_seconds'],segmentation_seconds=r['segmentation_seconds'],frames=r['frames'],fps=r['fps'],duration_sec=r['frames']/r['fps'],candidates=len(r['events']),classified=sum(e['status']=='ok' for e in r['events']),total_seconds=r['total_seconds'],warnings='; '.join(r['warnings']))
            for j,e in enumerate(r['events'],1):
                q=e.get('probabilities',{}); events.append(dict(video=rel,report_id=key,candidate_id=j,start_sec=e['start_sec'],end_sec=e['end_sec'],core_end_sec=e.get('core_end_sec'),status=e['status'],prediction=e.get('prediction'),**{f'p_{c}':q.get(c) for c in ('squat','semi_squat','stoop')},verification='unverified',error=e.get('error')))
        except Exception as exc:
            row.update(status='error',error=str(exc)); print('\nERROR:',exc)
        if row['status']=='ok':
            try:
                import matplotlib
                matplotlib.use('Agg')
                import matplotlib.pyplot as plt
                fig,ax=plt.subplots(figsize=(12,3.5)); ax.plot(r['timestamps'],r['score'],label='Body score')
                ax.axhline(pipeline.settings.start_threshold,ls='--',label='Start threshold'); ax.axhline(pipeline.settings.end_threshold,ls=':',label='End threshold')
                for j,e in enumerate(r['events'],1):
                    ax.axvspan(e['start_sec'],e['end_sec'],alpha=.2)
                    ax.axvline(e['core_end_sec'],ls=':',alpha=.6)
                    ax.text(e['start_sec'],.98,f"{j}: {e.get('prediction',e['status'])}",transform=ax.get_xaxis_transform(),va='top',fontsize=8)
                ax.set(xlabel='Seconds',title=rel); ax.legend(loc='lower right'); fig.tight_layout(); fig.savefig(folder/'timeline.png',dpi=130); plt.close(fig)
            except Exception as exc: print('Plot skipped:',exc)
        rows.append(row)
        write_csv(out/'video_summary.csv',rows,['video','report_id','status','frames','fps','duration_sec','candidates','classified','pose_seconds','segmentation_seconds','total_seconds','warnings','error'])
        write_csv(out/'candidate_predictions.csv',events,['video','report_id','candidate_id','start_sec','end_sec','core_end_sec','status','prediction','p_squat','p_semi_squat','p_stoop','verification','error'])
    write_csv(out/'review_candidates.csv',[dict(e,actual_activity='',review_note='') for e in events],['video','candidate_id','start_sec','end_sec','prediction','actual_activity','review_note'])
    write_csv(out/'review_videos.csv',[dict(r,actual_lift_count='',missed_lifts_note='') for r in rows],['video','status','candidates','classified','actual_lift_count','missed_lifts_note'])
    print('Results:',out)
if __name__=='__main__': main()
