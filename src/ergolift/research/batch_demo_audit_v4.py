"""Blind audit; never reads annotation or planned-action files."""
import argparse,json,time
from pathlib import Path
import numpy as np
from ergolift.research.batch_demo_audit import discover,write_csv
from inference_pipeline_v4 import Pipeline,report_all,ROOT,CONFIG,EXPECTED_HASH

def main():
    p=argparse.ArgumentParser(description=__doc__); p.add_argument('--input',type=Path,default=ROOT/'data/demo_validation/development'); p.add_argument('--output',type=Path,default=ROOT/'results/demo_v4_audit'); p.add_argument('--device',default='cuda'); p.add_argument('--weights',default='yolo26n-pose.pt'); p.add_argument('--tracker',choices=['bytetrack.yaml','botsort.yaml'],default='bytetrack.yaml'); p.add_argument('--plan-only',action='store_true'); a=p.parse_args()
    if not a.input.is_dir() or any(x in {'independent_test','_pending'} for x in a.input.resolve().parts): p.error('Select a development or multi_person folder')
    videos=discover(a.input)
    for v in videos: print(v.relative_to(a.input))
    print(len(videos),'videos')
    if not videos: p.error('No videos found')
    if a.plan_only: return
    pipe=Pipeline(a.device,a.weights,tracker=a.tracker); out=a.output/time.strftime('%Y%m%d_%H%M%S'); out.mkdir(parents=True,exist_ok=False)
    (out/'run_config.json').write_text(json.dumps(dict(detector_config=json.loads(CONFIG.read_text()),classifier_sha256=EXPECTED_HASH,weights=a.weights,device=a.device,tracker=a.tracker,min_confirmation_seconds=.75,verification='pose_only_unverified',input=str(a.input.resolve())),indent=2),encoding='utf-8')
    rows=[]; events=[]; tracks=[]
    for i,v in enumerate(videos,1):
        rel=v.relative_to(a.input).as_posix(); key=f'{i:03d}_{v.stem}'; print(f'[{i}/{len(videos)}] {rel}',flush=True); folder=out/key; folder.mkdir(); row=dict(video=rel,report_id=key)
        try:
            r=pipe.analyze(v,lambda f:print(f'\rPose tracking {f:.0%}',end='',flush=True),pose_output=folder/'poses.npz'); print()
            report=report_all(r); report['video']=rel; (folder/'report.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
            all_events=[e for person in r['people'].values() for e in person['events']]
            row.update(status='ok' if r['people'] else 'no_confirmed_track',frames=r['frames'],fps=r['fps'],duration_sec=r['frames']/r['fps'],candidates=len(all_events),classified=sum(e['status']=='ok' for e in all_events),pose_seconds=r['pose_seconds'],segmentation_seconds=r['segmentation_seconds'],total_seconds=r['total_seconds'],warnings='; '.join(r['warnings']),**r['tracking'])
            tracks.extend(dict(x,video=rel,report_id=key) for x in r['track_audit'])
            for j,e in enumerate(sorted(all_events,key=lambda e:(e['start_sec'],e['track_id'])),1):
                q=e.get('probabilities',{}); events.append(dict(video=rel,report_id=key,candidate_id=j,track_id=e['track_id'],bout_id=e['bout_id'],start_sec=e['start_sec'],end_sec=e['end_sec'],core_end_sec=e.get('core_end_sec'),status=e['status'],prediction=e.get('prediction'),**{f'p_{c}':q.get(c) for c in ('squat','semi_squat','stoop')},verification='unverified',error=e.get('error')))
            np.savez_compressed(folder/'signals.npz',timestamps=np.arange(r['frames'])/r['fps'],**{f'score_{tid}':person['score'] for tid,person in r['people'].items()})
            if r['people']:
                try:
                    import matplotlib
                    matplotlib.use('Agg')
                    import matplotlib.pyplot as plt
                    fig,axes=plt.subplots(len(r['people']),1,figsize=(12,3*len(r['people'])),squeeze=False,sharex=True)
                    for ax,(tid,person) in zip(axes[:,0],r['people'].items()):
                        ax.plot(person['timestamps'],person['score']); ax.axhline(pipe.settings.start_threshold,ls='--'); ax.axhline(pipe.settings.end_threshold,ls=':')
                        for e in person['events']:
                            ax.axvspan(e['start_sec'],e['end_sec'],alpha=.2); ax.text(e['start_sec'],.98,e.get('prediction',e['status']),transform=ax.get_xaxis_transform(),va='top',fontsize=8)
                        ax.set_ylabel(f'Track {tid}')
                    axes[-1,0].set_xlabel('Seconds'); fig.suptitle(rel); fig.tight_layout(); fig.savefig(folder/'timeline.png',dpi=130); plt.close(fig)
                except Exception as exc: print('Plot skipped:',exc)
        except Exception as exc: row.update(status='error',error=str(exc)); print('\nERROR:',exc)
        rows.append(row)
        write_csv(out/'video_summary.csv',rows,['video','report_id','status','frames','fps','duration_sec','raw_track_ids','confirmed_tracks','short_tracks','multi_track_frames','no_track_frames','reported_video_frames','candidates','classified','pose_seconds','segmentation_seconds','total_seconds','warnings','error'])
        write_csv(out/'candidate_predictions.csv',events,['video','report_id','candidate_id','track_id','bout_id','start_sec','end_sec','core_end_sec','status','prediction','p_squat','p_semi_squat','p_stoop','verification','error'])
        write_csv(out/'track_summary.csv',tracks,['video','report_id','track_id','observed_frames','first_sec','last_sec','bouts','confirmed_bouts','status','mean_confidence'])
    write_csv(out/'review_candidates.csv',[dict(e,actual_activity='',review_note='') for e in events],['video','candidate_id','track_id','start_sec','end_sec','prediction','actual_activity','review_note'])
    write_csv(out/'review_videos.csv',[dict(r,actual_lift_count='',missed_lifts_note='') for r in rows],['video','status','candidates','classified','actual_lift_count','missed_lifts_note'])
    print('Results:',out)
if __name__=='__main__': main()
