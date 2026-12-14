"""Temporal interpretation of V6's observed object/hand evidence.
No new detections, model weights or motion thresholds are introduced.
"""
from action_verifier_v6 import verify as verify_v6

MAX_PHASE_GAP_SECONDS = 0.65


def resolve_temporal(result, fps):
    """Accept an observed rise followed by placement only on a coherent track.

    Conservative by design: all conflicting evidence must refer to the same
    object, rising windows must precede descending windows, and at least one
    hand must support both phases without a long gap. Mixed/overlapping or
    reverse-order evidence remains uncertain. Does not split or merge events.
    """
    result = dict(result)
    if result.get('decision') != 'uncertain' or result.get('reason') != 'insufficient or conflicting observed trajectories':
        return result
    evidence = result.get('evidence', [])
    up = [q for q in evidence if q['vertical_rise'] > 0]
    down = [q for q in evidence if q['vertical_rise'] < 0]
    if not up or not down or fps <= 0:
        return result
    if len({q['object_track'] for q in up + down}) != 1:
        return result
    if max(q['last_frame'] for q in up) > min(q['first_frame'] for q in down):
        return result
    pairs = [(u,d) for u in up for d in down if u['hand'] == d['hand']
             and 0 <= (d['first_frame']-u['last_frame'])/fps <= MAX_PHASE_GAP_SECONDS]
    if not pairs:
        return result
    u,d = max(pairs, key=lambda pair: pair[0]['vertical_rise'])
    result.update(decision='lift_supported',
                  reason='observed same-object rise followed by placement-compatible descent',
                  temporal_phases={'object_track':u['object_track'],'hand':u['hand'],
                                   'lifting_frames':[u['first_frame'],u['last_frame']],
                                   'placement_frames':[d['first_frame'],d['last_frame']],
                                   'gap_seconds':(d['first_frame']-u['last_frame'])/fps})
    return result


def verify(event, pose, tracks, fps):
    return resolve_temporal(verify_v6(event, pose, tracks, fps), fps)


def guard_shared_objects(report):
    """Same ambiguity guard as V6, reapplied after cached decision changes."""
    supported = [(p['track_id'], e) for p in report['people'] for e in p['events']
                 if e['object_verification']['decision'] != 'uncertain']
    ambiguous = set()
    def ids(e):
        return {q['object_track'] for q in e['object_verification']['evidence']
                if abs(q['vertical_rise']) >= .4 and q['max_contact_gap'] <= .65}
    for i, (a,e) in enumerate(supported):
        for j, (b,g) in enumerate(supported[i+1:],i+1):
            if a != b and min(e['end_frame'],g['end_frame']) >= max(e['start_frame'],g['start_frame']) and ids(e)&ids(g):
                ambiguous.update([i,j])
    for i in ambiguous:
        v = supported[i][1]['object_verification']
        v.update(decision='uncertain',reason='shared object assignment ambiguous')
    return report
