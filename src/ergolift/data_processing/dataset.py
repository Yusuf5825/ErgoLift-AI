"""Shared PyTorch datasets for MLP and recurrent architectures."""
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from ergolift.paths import ROOT

class LiftingDataset(Dataset):
    def __init__(self, split='train', data_dir=ROOT/'data/processed/normalized', flatten=False, use_mask=True):
        if split not in ('train','val','test'): raise ValueError('Invalid split')
        with np.load(Path(data_dir)/f'{split}.npz',allow_pickle=False) as d:
            x=d['X']; y=d['y']; self.video_ids=d['video_ids']
        if x.ndim!=3 or x.shape[-1]!=24 or len(x)!=len(y) or not np.isfinite(x).all(): raise ValueError('Invalid normalized data')
        if not use_mask: x=x[:,:,:12]
        if flatten: x=x.reshape(len(x),-1)
        self.X=torch.from_numpy(np.ascontiguousarray(x,dtype=np.float32))
        self.y=torch.from_numpy(y.astype(np.int64))
    def __len__(self): return len(self.y)
    def __getitem__(self,i): return self.X[i],self.y[i]

def create_dataloaders(batch_size=16, flatten=False, use_mask=True, seed=42, data_dir=ROOT/'data/processed/normalized'):
    generator=torch.Generator().manual_seed(seed)
    return tuple(DataLoader(LiftingDataset(s,data_dir,flatten,use_mask),batch_size=batch_size,shuffle=(s=='train'),num_workers=0,generator=generator if s=='train' else None) for s in ('train','val','test'))

if __name__=='__main__':
    for flat in (False,True):
        loaders=create_dataloaders(flatten=flat)
        for s,loader in zip(('train','val','test'),loaders):
            x,y=next(iter(loader)); print(s,'flat=',flat,'X:',tuple(x.shape),'y:',tuple(y.shape),'N:',len(loader.dataset))
