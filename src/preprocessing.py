"""Resample movement features without bridging missing data. No fitted scaling here."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LABEL_MAP = {'squat': 0, 'semi_squat': 1, 'stoop': 2}


def resample_sequence(features, valid_mask, timestamps, steps=60, max_gap_seconds=0.22):
    x = np.asarray(features, dtype=float)
    mask = np.asarray(valid_mask, dtype=bool)
    t = np.asarray(timestamps, dtype=float)
    if x.ndim != 2 or mask.shape != x.shape or t.shape != (len(x),):
        raise ValueError('Invalid array shapes')
    if len(t) < 2 or steps < 2 or not np.isfinite(t).all() or np.any(np.diff(t) <= 0):
        raise ValueError('Invalid timestamps or steps')
    mask &= np.isfinite(x)
    target = np.linspace(t[0], t[-1], steps)
    out = np.full((steps, x.shape[1]), np.nan, dtype=np.float32)
    for i, q in enumerate(target):
        r = np.searchsorted(t, q)
        if r < len(t) and np.isclose(t[r], q, atol=1e-8, rtol=0):
            out[i, mask[r]] = x[r, mask[r]]
        elif r > 0 and np.isclose(t[r-1], q, atol=1e-8, rtol=0):
            out[i, mask[r-1]] = x[r-1, mask[r-1]]
        elif 0 < r < len(t) and t[r]-t[r-1] <= max_gap_seconds:
            good = mask[r-1] & mask[r]
            w = (q-t[r-1])/(t[r]-t[r-1])
            out[i, good] = (1-w)*x[r-1, good]+w*x[r, good]
    return out, np.isfinite(out), target-t[0]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/processed/feature_extraction_report.csv')
    p.add_argument('--output', type=Path, default=ROOT/'data/processed/resampled')
    p.add_argument('--steps', type=int, default=60)
    args = p.parse_args()
    df = pd.read_csv(args.input)
    if not df.video_id.is_unique: raise ValueError('Duplicate video IDs')
    args.output.mkdir(parents=True, exist_ok=True)
    xs, masks, times, labels, rows, report = [], [], [], [], [], []
    names = None
    for _, row in df.iterrows():
        meta = {k: row[k] for k in ['video_id','subject_id','source','camera_type','label']}
        try:
            if row.status != 'ok': raise ValueError(str(row.get('error', 'Upstream error')))
            if pd.isna(row.subject_id): raise ValueError('Missing subject ID')
            path = Path(row.feature_path)
            if not path.is_absolute(): path = ROOT/path
            with np.load(path, allow_pickle=False) as data:
                n = data['feature_names'].astype(str)
                if n.shape != (12,) or len(set(n)) != 12: raise ValueError('Expected 12 unique features')
                if names is not None and not np.array_equal(n, names): raise ValueError('Feature order mismatch')
                x, m, t = resample_sequence(data['features'], data['valid_mask'], data['timestamps'], args.steps)
            if x.shape != (args.steps, 12) or not m.any(): raise ValueError('Invalid resampled features')
            label = LABEL_MAP[row.label]
            names = n
            xs.append(x); masks.append(m); times.append(t); labels.append(label)
            rows.append({**meta, 'array_index': len(xs)-1, 'label_id': label})
            report.append({**meta, 'status':'ok', 'coverage':m.mean(), 'original_frames':row.frames, **{f'{a}_coverage':m[:,j].mean() for j,a in enumerate(n)}})
            print(f'{row.video_id}: {x.shape} | coverage {m.mean():.1%}', flush=True)
        except Exception as e:
            report.append({**meta, 'status':'error','error':str(e)})
            print(f'{row.video_id}: ERROR {e}', flush=True)
    pd.DataFrame(report).to_csv(args.output/'resampling_report.csv', index=False)
    if not xs: raise RuntimeError('No usable sequences; see report')
    np.savez_compressed(args.output/'sequences.npz', X=np.stack(xs), mask=np.stack(masks), timestamps=np.stack(times), y=np.array(labels,dtype=np.int64), feature_names=names, video_ids=np.array([r['video_id'] for r in rows],dtype=str))
    pd.DataFrame(rows).to_csv(args.output/'metadata.csv',index=False)
    print('X:', np.stack(xs).shape, '| Saved:', args.output, flush=True)

if __name__ == '__main__':
    main()
