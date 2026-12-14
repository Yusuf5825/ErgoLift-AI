"""Fit feature-wise standardization on valid training values only."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]

def fit_scaler(x,mask):
    valid=np.asarray(mask,bool)&np.isfinite(x)
    count=valid.sum(axis=(0,1))
    if (count==0).any(): raise ValueError('Feature without valid training values')
    safe=np.where(valid,x,0).astype(np.float64)
    mean=safe.sum(axis=(0,1))/count
    var=np.where(valid,(safe-mean)**2,0).sum(axis=(0,1))/count
    std=np.sqrt(var); std[std<1e-8]=1
    return mean,std

def transform(x,mask,mean,std):
    valid=np.asarray(mask,bool)&np.isfinite(x)
    z=np.where(valid,(x-mean)/std,0).astype(np.float32)
    return np.concatenate([z,valid.astype(np.float32)],axis=-1)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/processed/resampled')
    p.add_argument('--splits',type=Path,default=ROOT/'data/splits')
    p.add_argument('--output',type=Path,default=ROOT/'data/processed/normalized')
    a=p.parse_args()
    with np.load(a.input/'sequences.npz',allow_pickle=False) as d:
        x=d['X']; mask=d['mask']; y=d['y']; ids=d['video_ids']; names=d['feature_names']
    meta=pd.read_csv(a.splits/'split_manifest.csv').sort_values('array_index').reset_index(drop=True)
    if not np.array_equal(meta.array_index,np.arange(len(x))) or not np.array_equal(ids,meta.video_id) or not np.array_equal(y,meta.label_id): raise ValueError('Split manifest and sequences do not align')
    if meta.groupby('subject_id').split.nunique().max()!=1: raise ValueError('Subject leakage')
    if set(meta.split)!= {'train','val','test'}: raise ValueError('Invalid split names')
    train=meta.split.to_numpy()=='train'
    mean,std=fit_scaler(x[train],mask[train])
    a.output.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(a.output/'scaler.npz',mean=mean,std=std,feature_names=names)
    full_names=np.concatenate([names,np.char.add(names.astype(str),'_valid')])
    for s in ['train','val','test']:
        i=np.flatnonzero(meta.split.to_numpy()==s)
        z=transform(x[i],mask[i],mean,std)
        if not np.isfinite(z).all(): raise ValueError('Nonfinite output')
        np.savez_compressed(a.output/f'{s}.npz',X=z,y=y[i],video_ids=ids[i],feature_names=full_names)
        print(s,z.shape, 'labels:',np.bincount(y[i],minlength=3))
    print('Saved:',a.output)
if __name__=='__main__': main()
