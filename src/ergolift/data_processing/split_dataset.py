"""Deterministic subject-disjoint split, using only labels and metadata."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from ergolift.paths import ROOT
LABEL_MAP = {'squat':0,'semi_squat':1,'stoop':2}
NAMES = ['train','val','test']

def make_split(meta, seed=42, trials=30000):
    if meta.subject_id.isna().any() or not meta.video_id.is_unique:
        raise ValueError('Missing subject or duplicate video ID')
    subjects = sorted(meta.subject_id.unique())
    counts = pd.crosstab(meta.subject_id, meta.label_id).reindex(index=subjects,columns=[0,1,2],fill_value=0).to_numpy()
    target = np.array([.70,.15,.15])
    totals = counts.sum(axis=0)
    rng = np.random.default_rng(seed)
    best = None; best_score = np.inf
    fixed = {'custom_p01':0,'custom_p02':2}
    fixed = {subjects.index(k):v for k,v in fixed.items() if k in subjects}
    free = np.array([i for i in range(len(subjects)) if i not in fixed],dtype=int)
    for _ in range(trials):
        assignment = np.zeros(len(subjects),dtype=int)
        for i,s in fixed.items(): assignment[i]=s
        assignment[free] = rng.choice(3,len(free),p=[.70,.18,.12])
        c = np.stack([counts[assignment==s].sum(axis=0) for s in range(3)])
        if (c==0).any(): continue
        size = c.sum(axis=1)/totals.sum()
        score = 3*np.sum((size-target)**2) + np.mean((c/totals-target[:,None])**2)
        if score < best_score: best_score=score; best=assignment.copy()
    if best is None: raise ValueError('No valid split found; check subject/class counts')
    mapping = dict(zip(subjects,[NAMES[i] for i in best]))
    out=meta.copy(); out['split']=out.subject_id.map(mapping)
    assert out.groupby('subject_id').split.nunique().max()==1
    return out

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/processed/resampled')
    p.add_argument('--output',type=Path,default=ROOT/'data/splits')
    p.add_argument('--seed',type=int,default=42)
    a=p.parse_args()
    meta=pd.read_csv(a.input/'metadata.csv')
    with np.load(a.input/'sequences.npz',allow_pickle=False) as d:
        if not np.array_equal(d['video_ids'],meta.video_id.to_numpy()) or not np.array_equal(d['y'],meta.label_id.to_numpy()): raise ValueError('Metadata and arrays do not align')
    if not np.array_equal(meta.array_index.to_numpy(),np.arange(len(meta))): raise ValueError('Invalid array indices')
    if not np.array_equal(meta.label.map(LABEL_MAP).to_numpy(),meta.label_id.to_numpy()): raise ValueError('Invalid labels')
    out=make_split(meta,a.seed)
    a.output.mkdir(parents=True,exist_ok=True)
    out.to_csv(a.output/'split_manifest.csv',index=False)
    for s in NAMES: out[out.split==s].to_csv(a.output/f'{s}.csv',index=False)
    print(pd.crosstab(out.split,out.label).reindex(NAMES))
    print('\nSource distribution:\n',pd.crosstab(out.split,out.source))
    print('\nSubjects:\n',out.groupby('split').subject_id.nunique())
    print('\nSaved:',a.output)
if __name__=='__main__': main()
