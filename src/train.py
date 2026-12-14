"""Shared training loop. Test set is evaluated only on explicit request."""
import argparse, json, random, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from dataset import LiftingDataset
from torch.utils.data import DataLoader
from evaluate import evaluate, compute_metrics, detailed_report, CLASS_NAMES
from models.mlp import MLP
from models.mlp_v2 import MLPV2
from models.lstm import LSTM
from models.lstm_v2 import LSTMV2
from models.gru import GRU
from models.gru_attention import GRUAttention

MODEL_REGISTRY = {"mlp": MLP, "mlp_v2": MLPV2, "lstm": LSTM, "lstm_v2": LSTMV2, "gru": GRU, "gru_attention": GRUAttention}

ROOT=Path(__file__).resolve().parents[1]

def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def train_epoch(model,loader,criterion,optimizer,device,grad_clip=0.0):
    model.train(); total=0.; ys=[]; ps=[]
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        optimizer.zero_grad(set_to_none=True)
        logits=model(x); loss=criterion(logits,y)
        loss.backward()
        if grad_clip > 0:
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=grad_clip)
        optimizer.step()
        total+=loss.item()*len(y)
        ys.extend(y.cpu().tolist()); ps.extend(logits.detach().argmax(1).cpu().tolist())
    return {'loss':total/len(ys),**compute_metrics(ys,ps)}

def fit(model,train_loader,val_loader,device,output,epochs=100,lr=.001,weight_decay=.0001,patience=15,config=None, scheduler_type="plateau", min_lr=1e-5, min_epochs=0, grad_clip=0.0, label_smoothing=0.0):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    if not 0 <= label_smoothing <= 1:
        raise ValueError("label_smoothing must be between 0 and 1")
    model.to(device)
    train_criterion=nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    eval_criterion=nn.CrossEntropyLoss()
    optimizer=torch.optim.AdamW(model.parameters(),lr=lr,weight_decay=weight_decay)
    if scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=min_lr)
    elif scheduler_type == "plateau":
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=.5, patience=5, min_lr=min_lr)
    else:
        raise ValueError(f"Unknown scheduler: {scheduler_type}")
    best_f1=-1.; best_loss=float('inf'); stale=0; history=[]; start=time.perf_counter()
    for epoch in range(1,epochs+1):
        current_lr=optimizer.param_groups[0]['lr']
        tr=train_epoch(model,train_loader,train_criterion,optimizer,device,grad_clip)
        va=evaluate(model,val_loader,eval_criterion,device)
        if scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(va['loss'])
        row={'epoch':epoch,'lr':current_lr,**{'train_'+k:v for k,v in tr.items()},**{'val_'+k:va[k] for k in ('loss','accuracy','precision','recall','macro_f1')}}
        history.append(row)
        improved=va['macro_f1']>best_f1+1e-9 or (abs(va['macro_f1']-best_f1)<=1e-9 and va['loss']<best_loss-1e-6)
        if improved:
            best_f1=va['macro_f1']; best_loss=va['loss']; stale=0
            torch.save({'model_state_dict':model.state_dict(),'epoch':epoch,'val_macro_f1':best_f1,'config':config or {},'class_names':CLASS_NAMES},output/'best.pt')
        else: stale+=1
        pd.DataFrame(history).to_csv(output/'history.csv',index=False)
        print(f"Epoch {epoch:03d} | lr {current_lr:.7f} | train loss {tr['loss']:.4f} | val loss {va['loss']:.4f} | train F1 {tr['macro_f1']:.3f} | val F1 {va['macro_f1']:.3f}"+(' *' if improved else ''),flush=True)
        if epoch >= min_epochs and stale >= patience:
            print(f"Early stopping at epoch {epoch}", flush=True)
            break
    ckpt=torch.load(output/'best.pt',map_location=device,weights_only=True)
    model.load_state_dict(ckpt['model_state_dict'])
    result=evaluate(model,val_loader,eval_criterion,device)
    save_report(result,output,'val',val_loader.dataset.video_ids)
    summary={'best_epoch':ckpt['epoch'],'training_seconds':time.perf_counter()-start,'parameters':sum(p.numel() for p in model.parameters()),'config':config or {}}
    (output/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    return pd.DataFrame(history)

def save_report(result,output,split,video_ids):
    output=Path(output); output.mkdir(parents=True,exist_ok=True)
    scalar={k:v for k,v in result.items() if np.isscalar(v)}
    (output/f'{split}_metrics.json').write_text(json.dumps({**scalar,**detailed_report(result)},indent=2),encoding='utf-8')
    df=pd.DataFrame({'video_id':video_ids,'y_true':result['y_true'],'y_pred':result['y_pred']})
    for i,name in enumerate(CLASS_NAMES): df['prob_'+name]=result['probabilities'][:,i]
    df.to_csv(output/f'{split}_predictions.csv',index=False)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data-dir',type=Path,default=ROOT/'data/processed/normalized'); p.add_argument('--output',type=Path,default=None)
    p.add_argument('--model', choices=MODEL_REGISTRY, default='mlp')
    p.add_argument('--epochs',type=int,default=100); p.add_argument('--batch',type=int,default=16); p.add_argument('--seed',type=int,default=42)
    p.add_argument('--lr',type=float,default=None); p.add_argument('--weight-decay',type=float,default=None); p.add_argument('--patience',type=int,default=None)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu'); p.add_argument('--no-mask',action='store_true'); p.add_argument('--test-only',action='store_true')
    p.add_argument('--scheduler', choices=['plateau', 'cosine'], default='plateau')
    p.add_argument('--min-lr', type=float, default=1e-5)
    p.add_argument('--min-epochs', type=int, default=0)
    p.add_argument('--grad-clip', type=float, default=None)
    p.add_argument('--label-smoothing', type=float, default=0.0)
    a=p.parse_args()
    if not 0 <= a.label_smoothing <= 1:
        p.error('label-smoothing must be between 0 and 1')
    if a.grad_clip is None: a.grad_clip = 1.0 if a.model in ('lstm', 'lstm_v2', 'gru', 'gru_attention') else 0.0
    if not np.isfinite(a.grad_clip) or a.grad_clip < 0: p.error('grad-clip must be finite and nonnegative')
    a.output = a.output if a.output is not None else ROOT/'results'/a.model
    defaults = {'mlp': (.001, .0001, 15), 'mlp_v2': (.0005, .001, 10), 'lstm': (.001, .001, 25), 'lstm_v2': (.001, .001, 25), 'gru': (.0005, .001, 15), 'gru_attention': (.0005, .001, 15)}[a.model]
    a.lr = defaults[0] if a.lr is None else a.lr
    a.weight_decay = defaults[1] if a.weight_decay is None else a.weight_decay
    a.patience = defaults[2] if a.patience is None else a.patience
    if a.epochs < 1 or a.batch < 1 or a.patience < 1:
        p.error("epochs, batch and patience must be positive")
    if not 0 <= a.min_epochs <= a.epochs:
        p.error("min-epochs must be between zero and epochs")
    if not 0 <= a.min_lr <= a.lr or a.lr <= 0:
        p.error("Require 0 <= min-lr <= lr and lr > 0")
    seed_everything(a.seed); device=torch.device(a.device)
    if a.test_only:
        ckpt=torch.load(a.output/'best.pt',map_location=device,weights_only=True); cfg=ckpt['config']
        ds=LiftingDataset('test',a.data_dir,use_mask=cfg['use_mask']); model=MODEL_REGISTRY[cfg.get('model','mlp')](cfg['input_size']).to(device); model.load_state_dict(ckpt['model_state_dict'])
        result=evaluate(model,DataLoader(ds,batch_size=a.batch),nn.CrossEntropyLoss(),device); save_report(result,a.output,'test',ds.video_ids)
        print({k:v for k,v in result.items() if np.isscalar(v)}); return
    tr=LiftingDataset('train',a.data_dir,use_mask=not a.no_mask); va=LiftingDataset('val',a.data_dir,use_mask=not a.no_mask)
    cfg={'input_size':int(tr.X.shape[-1]) if a.model in ('lstm', 'lstm_v2', 'gru', 'gru_attention') else int(np.prod(tr.X.shape[1:])),'use_mask':not a.no_mask,'seed':a.seed,'lr':a.lr,'weight_decay':a.weight_decay,'batch_size':a.batch,'epochs':a.epochs,'patience':a.patience,'model':a.model}
    cfg.update({'scheduler': a.scheduler, 'min_lr': a.min_lr, 'min_epochs': a.min_epochs, 'grad_clip': a.grad_clip, 'label_smoothing': a.label_smoothing})
    model=MODEL_REGISTRY[a.model](cfg['input_size']); print('Device:',device,'Train:',len(tr),'Validation:',len(va),flush=True)
    fit(model,DataLoader(tr,batch_size=a.batch,shuffle=True,generator=torch.Generator().manual_seed(a.seed)),DataLoader(va,batch_size=a.batch),device,a.output,a.epochs,a.lr,a.weight_decay,a.patience,cfg, scheduler_type=a.scheduler, min_lr=a.min_lr, min_epochs=a.min_epochs, grad_clip=a.grad_clip, label_smoothing=a.label_smoothing)

if __name__=='__main__': main()
