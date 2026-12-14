# %%
from pathlib import Path
import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display
ROOT=next(p for p in (Path.cwd(), *Path.cwd().parents) if (p / 'src' / 'ergolift').is_dir())
OUT=ROOT/'results/dataset_v2/final_test'
runs=pd.read_csv(OUT/'test_runs.csv')
summary=pd.read_csv(OUT/'test_summary.csv')
pred=pd.read_csv(OUT/'test_predictions.csv')
groups=pd.read_csv(OUT/'group_metrics.csv')
val=pd.read_csv(ROOT/'results/dataset_v2/multi_seed/summary.csv')
assert len(runs)==60 and runs.groupby('model').seed.nunique().eq(5).all()
assert len(pred)==60*23
primary=runs[(runs.model=='angles_only') & (runs.seed==7)]
assert len(primary)==1
print('Frozen primary model (selected before test):')
display(primary.drop(columns=['checkpoint_sha256']).T)
# %%
comparison=val[['model','f1_mean','f1_std']].merge(summary,on='model',suffixes=('_val','_test'),validate='one_to_one')
comparison=comparison.sort_values('f1_mean_val',ascending=False)
display(comparison.round(4))
fig,ax=plt.subplots(figsize=(12,7)); pos=np.arange(len(comparison));
ax.barh(pos-.18,comparison.f1_mean_val*100,.36,xerr=comparison.f1_std_val*100,label='Validation'); ax.barh(pos+.18,comparison.f1_mean_test*100,.36,xerr=comparison.f1_std_test*100,label='Test'); ax.set_yticks(pos,comparison.model); ax.invert_yaxis(); ax.set_xlabel('Macro F1 (%) — mean ± sample SD'); ax.legend(); fig.tight_layout(); plt.show()
# %%
from sklearn.metrics import ConfusionMatrixDisplay, classification_report
labels=['Squat','Semi-squat','Stoop']
p=pred[(pred.model=='angles_only')&(pred.seed==7)]
ConfusionMatrixDisplay.from_predictions(p.y_true,p.y_pred,labels=[0,1,2],display_labels=labels,cmap='Blues'); plt.title('Frozen primary model — test'); plt.show()
print(classification_report(p.y_true,p.y_pred,labels=[0,1,2],target_names=labels,zero_division=0))
display(p[p.y_true!=p.y_pred])
# %%
# Confusion matrices for every architecture using predeclared common seed 42.
fig,axes=plt.subplots(3,4,figsize=(15,11));
for ax,(name,g) in zip(axes.flat,pred[pred.seed==42].groupby('model')):
    ConfusionMatrixDisplay.from_predictions(g.y_true,g.y_pred,labels=[0,1,2],display_labels=labels,ax=ax,cmap='Blues',colorbar=False); ax.set_title(name); ax.tick_params(axis='x',labelrotation=30)
fig.tight_layout(); plt.show()
# %%
print('Primary model — groups (macro F1 over classes present in each group)')
display(groups[(groups.model=='angles_only')&(groups.seed==7)].round(4))
group_summary=groups.groupby(['model','group_type','group']).agg(n=('n','first'),accuracy_mean=('accuracy','mean'),f1_mean=('macro_f1','mean'),f1_std=('macro_f1','std')).reset_index()
display(group_summary.round(4))
# %%
display(summary[['model','parameters','cpu_ms_mean','gpu_ms_mean']].round(4))
summary.set_index('model')[['cpu_ms_mean','gpu_ms_mean']].plot.bar(figsize=(13,5)); plt.ylabel('Median single-sequence forward latency (ms), averaged across seeds'); plt.title('Classifier only — excludes pose and preprocessing'); plt.tight_layout(); plt.show()
# %%
# Seed variability is not independent participant variability.
seed_table=runs.pivot(index='seed',columns='model',values='macro_f1')*100
display(seed_table.round(2)); seed_table.plot(marker='o',figsize=(13,6)); plt.ylabel('Test Macro F1 (%)'); plt.xlabel('Seed'); plt.tight_layout(); plt.show()
