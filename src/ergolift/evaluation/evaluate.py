"""Shared evaluation for three-class lifting classifiers."""
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report

CLASS_NAMES = ['squat','semi_squat','stoop']

def compute_metrics(y, pred):
    p,r,f,_ = precision_recall_fscore_support(y,pred,labels=[0,1,2],average='macro',zero_division=0)
    return dict(accuracy=float(accuracy_score(y,pred)),precision=float(p),recall=float(r),macro_f1=float(f))

@torch.inference_mode()
def evaluate(model, loader, criterion, device):
    model.eval()
    loss_sum=0.; ys=[]; ps=[]; probabilities=[]
    for x,y in loader:
        x,y=x.to(device),y.to(device)
        logits=model(x)
        loss_sum += criterion(logits,y).item()*len(y)
        ys.extend(y.cpu().tolist()); ps.extend(logits.argmax(1).cpu().tolist())
        probabilities.extend(logits.softmax(1).cpu().tolist())
    if not ys: raise ValueError('Empty evaluation loader')
    return {'loss':loss_sum/len(ys),**compute_metrics(ys,ps), 'y_true':np.asarray(ys), 'y_pred':np.asarray(ps), 'probabilities':np.asarray(probabilities)}

def detailed_report(result):
    y,p=result['y_true'],result['y_pred']
    return {'confusion_matrix':confusion_matrix(y,p,labels=[0,1,2]).tolist(), 'classification_report':classification_report(y,p,labels=[0,1,2],target_names=CLASS_NAMES,output_dict=True,zero_division=0)}
