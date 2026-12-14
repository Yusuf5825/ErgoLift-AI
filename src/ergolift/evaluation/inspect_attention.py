"""Export validation attention weights and plots without accessing test data."""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from ergolift.data_processing.dataset import LiftingDataset
from models.gru_attention import GRUAttention

from ergolift.paths import ROOT

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir', type=Path, default=ROOT/'data/dataset_v2/normalized')
    p.add_argument('--run-dir', type=Path, default=ROOT/'results/dataset_v2/gru_attention')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    a = p.parse_args()
    device = torch.device(a.device)
    ckpt = torch.load(a.run_dir/'best.pt', map_location=device, weights_only=True)
    cfg = ckpt['config']
    if cfg['model'] != 'gru_attention': raise ValueError('Expected GRUAttention checkpoint')
    ds = LiftingDataset('val', a.data_dir, use_mask=cfg['use_mask'])
    model = GRUAttention(cfg['input_size']).to(device)
    model.load_state_dict(ckpt['model_state_dict']); model.eval()
    weights, preds, probs = [], [], []
    with torch.inference_mode():
        for x, _ in DataLoader(ds, batch_size=16, shuffle=False):
            logits, w = model(x.to(device), return_attention=True)
            prob = logits.softmax(1)
            weights.extend(w.cpu().numpy()); preds.extend(prob.argmax(1).cpu().tolist()); probs.extend(prob.cpu().numpy())
    weights = np.asarray(weights); probs = np.asarray(probs)
    assert np.allclose(weights.sum(1), 1, atol=1e-6)
    out = a.run_dir/'attention'; out.mkdir(parents=True, exist_ok=True)
    names = ckpt['class_names']; progress = np.linspace(0, 100, weights.shape[1])
    rows = []
    for i, vid in enumerate(ds.video_ids):
        true = int(ds.y[i]); pred = preds[i]
        for j, w in enumerate(weights[i]):
            rows.append(dict(video_id=str(vid), true_label=names[true], predicted_label=names[pred], step=j, movement_progress=progress[j], attention_weight=float(w), confidence=float(probs[i,pred])))
        fig, ax = plt.subplots(figsize=(9,4))
        ax.plot(progress, weights[i], label='Attention weight')
        ax.axhline(1/len(progress), linestyle='--', label='Uniform reference')
        ax.set(xlabel='Movement progress (%)', ylabel='Attention weight', title=f'{vid}: {names[true]} → {names[pred]}')
        ax.legend(); ax.grid(alpha=.25); fig.tight_layout(); fig.savefig(out/f'{i:03d}_{vid}.png', dpi=140); plt.close(fig)
    pd.DataFrame(rows).to_csv(out/'attention_weights.csv', index=False)
    fig, ax = plt.subplots(figsize=(9,4))
    for i,name in enumerate(names):
        mask = ds.y.numpy()==i
        if mask.any(): ax.plot(progress, weights[mask].mean(0), label=name)
    ax.axhline(1/len(progress), linestyle='--', label='Uniform reference'); ax.legend(); ax.grid(alpha=.25)
    ax.set(xlabel='Movement progress (%)', ylabel='Mean attention weight', title='Validation: attention by true class')
    fig.tight_layout(); fig.savefig(out/'class_attention.png', dpi=150); plt.close(fig)
    print('Saved', len(ds), 'validation videos to', out)

if __name__ == '__main__': main()
