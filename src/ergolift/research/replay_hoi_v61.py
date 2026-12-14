"""Re-evaluate cached V6 evidence and export diagnostics without inference."""
import argparse,csv,json,time,shutil
from pathlib import Path
from action_verifier_v61 import resolve_temporal, guard_shared_objects
from ergolift.paths import ROOT


def write_csv(path, rows, fields):
    with path.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields.split()); w.writeheader(); w.writerows(rows)


def plot_event(path, event, tracks, fps):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,4))
    lo,hi=event['start_frame'],event['end_frame']
    evidence=event['object_verification']['evidence']
    selected={str(q['object_track']) for q in evidence}
    for oid,obs in tracks.items():
        pts=[(f/fps,(b[1]+b[3])/2) for f,b,c in obs if lo<=f<=hi]
        if not pts: continue
        # Break the line across missing observations; do not imply imputed tracks.
        groups=[[]]
        for t,y in pts:
            if groups[-1] and t-groups[-1][-1][0]>.45: groups.append([])
            groups[-1].append((t,y))
        for i,g in enumerate(groups):
            ax.plot(*zip(*g),marker='.',markersize=3,alpha=.9 if oid in selected else .3,
                    label=f'Object {oid}' if i==0 and oid in selected else None)
    for q in evidence:
        ax.axvspan(q['first_frame']/fps,q['last_frame']/fps,color='green' if q['vertical_rise']>0 else 'blue',alpha=.12)
    ax.invert_yaxis(); ax.set(xlabel='Time (s)',ylabel='Object center Y (pixels; upward is higher)',title=event['object_verification']['decision']+' | '+event.get('prediction','unknown'))
    if selected: ax.legend(loc='best')
    ax.grid(alpha=.2); fig.tight_layout(); fig.savefig(path,dpi=130); plt.close(fig)


def replay(audit,out,plots=False):
    paths=sorted(audit.glob('*/report.json'))
    if not paths: raise ValueError('No cached V6 reports found')
    out.mkdir(parents=True,exist_ok=False)
    rows=[]; summaries=[]; diagnostics=[]
    config=dict(source_audit=str(audit),verification='object_evidence_v2_1',mode='cached_evidence_replay',max_phase_gap_seconds=.65)
    (out/'config.json').write_text(json.dumps(config,indent=2),encoding='utf-8')
    for path in paths:
        r=json.loads(path.read_text(encoding='utf-8-sig')); fps=float(r['fps'])
        if r.get('verification')!='object_evidence_v2': raise ValueError(f'Expected V6 report: {path}')
        folder=out/path.parent.name; folder.mkdir()
        trackfile=path.parent/'object_tracks.json'; tracks=json.loads(trackfile.read_text(encoding='utf-8-sig'))
        shutil.copyfile(trackfile,folder/'object_tracks.json')
        old={}; start=time.perf_counter()
        for p in r['people']:
            for i,e in enumerate(p['events']):
                v=e['object_verification']; old[(p['track_id'],i)]=v['decision']
                e['object_verification']=resolve_temporal(v,fps)
        guard_shared_objects(r)
        r['verification']='object_evidence_v2_1'; r['temporal_replay_seconds']=time.perf_counter()-start
        decisions=[]
        for p in r['people']:
            for i,e in enumerate(p['events']):
                v=e['object_verification']; decision=v['decision']; previous=old[(p['track_id'],i)]; decisions.append(decision)
                rows.append(dict(video=r['video'],track_id=p['track_id'],start_sec=e['start_sec'],end_sec=e['end_sec'],prediction=e.get('prediction'),previous_verification=previous,verification=decision,changed=previous!=decision,reason=v['reason'],evidence=json.dumps(v['evidence']),temporal_phases=json.dumps(v.get('temporal_phases',{}))))
                for oid,obs in tracks.items():
                    pts=[(f,b,c) for f,b,c in obs if e['start_frame']<=f<=e['end_frame']]
                    if not pts: continue
                    ys=[(b[1]+b[3])/2 for f,b,c in pts]
                    diagnostics.append(dict(video=r['video'],track_id=p['track_id'],event=i+1,object_track=oid,observations=len(pts),first_sec=pts[0][0]/fps,last_sec=pts[-1][0]/fps,center_y_range_px=max(ys)-min(ys),mean_confidence=sum(c for f,b,c in pts)/len(pts),used_in_evidence=any(str(q['object_track'])==oid for q in v['evidence'])))
                if plots: plot_event(folder/f'track_{p["track_id"]}_event_{i+1}.png',e,tracks,fps)
        summaries.append(dict(video=r['video'],status='ok',candidates=len(decisions),lift_supported=decisions.count('lift_supported'),lowering_supported=decisions.count('lowering_supported'),uncertain=decisions.count('uncertain'),changed=sum(old[(p['track_id'],i)]!=e['object_verification']['decision'] for p in r['people'] for i,e in enumerate(p['events'])),cached_object_seconds=r.get('object_seconds'),temporal_replay_seconds=r['temporal_replay_seconds'],error=''))
        (folder/'report.json').write_text(json.dumps(r,indent=2,allow_nan=False),encoding='utf-8')
    write_csv(out/'verification_candidates.csv',rows,'video track_id start_sec end_sec prediction previous_verification verification changed reason evidence temporal_phases')
    write_csv(out/'video_summary.csv',summaries,'video status candidates lift_supported lowering_supported uncertain changed cached_object_seconds temporal_replay_seconds error')
    write_csv(out/'object_diagnostics.csv',diagnostics,'video track_id event object_track observations first_sec last_sec center_y_range_px mean_confidence used_in_evidence')
    return summaries


def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit',type=Path); p.add_argument('--plots',action='store_true'); a=p.parse_args()
    audit=a.audit
    if audit is None:
        candidates=[d for d in (ROOT/'results/demo_v6_audit').glob('*') if d.is_dir() and (d/'video_summary.csv').exists()]
        if not candidates: p.error('No V6 audit found; pass --audit')
        audit=max(candidates,key=lambda d:d.stat().st_mtime)
    out=ROOT/'results/demo_v61_audit'/str(time.time_ns()); print('Source:',audit)
    for row in replay(audit,out,a.plots): print(row)
    print('Output:',out)
if __name__=='__main__': main()
