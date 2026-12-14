"""Decision diversity: descriptive, not independent observations or calibrated confidence."""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
from model_benchmark import NAMES, CLASSES, representatives

PROBS=['prob_'+c for c in CLASSES]

def decisions(p,v=None,video=False):
    d=pd.DataFrame(p).copy()
    if d.empty: return pd.DataFrame()
    if video:
        if not {'status','verification','prediction',*PROBS}.issubset(d): return pd.DataFrame()
        d=d[(d.status=='ok')&(d.verification=='lift_supported')].copy(); d['sample']=d.event; d['label']=d.prediction
    else:
        d['sample']=d.video_id; d['label']=d.y_pred.map(dict(enumerate(CLASSES))); d['truth']=d.y_true.map(dict(enumerate(CLASSES)))
        if v is not None: d=d.merge(representatives(v)[['model','seed']],on=['model','seed'],validate='many_to_one')
    if d.empty: return d
    d['checkpoint']=[f'{NAMES.get(m,m)} / {s}' for m,s in zip(d.model,d.seed)]
    if d.duplicated(['sample','checkpoint']).any(): raise ValueError('Tekrarlanan örnek/checkpoint')
    q=d[PROBS].to_numpy(float)
    if not np.isfinite(q).all() or (q<0).any() or not np.allclose(q.sum(1),1,atol=1e-5): raise ValueError('Geçersiz olasılıklar')
    if not np.array_equal(np.asarray(CLASSES)[q.argmax(1)],d.label.to_numpy()): raise ValueError('Etiket/olasılık uyuşmazlığı')
    s=np.sort(q,axis=1); d['margin']=s[:,-1]-s[:,-2]; d['entropy']=-np.sum(q*np.log(np.clip(q,1e-30,1)),axis=1)/np.log(3)
    if 'truth' in d: d['correct']=d.label==d.truth
    return d

def summarize(d):
    if d.empty: return pd.DataFrame(),pd.DataFrame(),pd.DataFrame(),pd.DataFrame()
    matrix=d.pivot(index='sample',columns='checkpoint',values='label'); votes=matrix.apply(lambda r:r.value_counts(),axis=1).reindex(columns=CLASSES,fill_value=0).fillna(0).astype(int)
    votes['n']=matrix.notna().sum(1); votes['agreement']=votes[CLASSES].max(axis=1)/votes.n; votes['majority']=votes[CLASSES].apply(lambda r:' / '.join(r.index[r==r.max()]),axis=1)
    stats=d.groupby('sample').agg(mean_entropy=('entropy','mean'),mean_margin=('margin','mean')); votes=votes.join(stats)
    if 'truth' in d:
        if d.groupby('sample').truth.nunique().max()!=1: raise ValueError('Referans etiket uyuşmazlığı')
        votes=votes.join(d.groupby('sample').agg(truth=('truth','first'),correct_rate=('correct','mean')))
    votes=votes.sort_values(['correct_rate','agreement','mean_margin'] if 'correct_rate' in votes else ['agreement','mean_margin'])
    a=pd.DataFrame(index=matrix.columns,columns=matrix.columns,dtype=float); n=a.copy()
    for i in matrix:
        for j in matrix:
            valid=matrix[i].notna()&matrix[j].notna(); n.loc[i,j]=valid.sum(); a.loc[i,j]=(matrix.loc[valid,i]==matrix.loc[valid,j]).mean() if valid.any() else np.nan
    return matrix.loc[votes.index],votes,a,n.astype(int)

def heatmap(matrix,agreement=False):
    fig,ax=plt.subplots(figsize=(max(8,min(18,len(matrix.columns)*.30+3)),max(3,min(16,len(matrix)*.30+2))))
    if agreement:
        im=ax.imshow(matrix.to_numpy(float)*100,vmin=0,vmax=100,cmap='Greens',aspect='auto'); fig.colorbar(im,ax=ax,label='Uyum (%)')
    else:
        z=matrix.apply(lambda c:c.map(dict(zip(CLASSES,range(3))))).to_numpy(float); cmap=ListedColormap(['#2c8050','#db9d42','#507caa']); cmap.set_bad('#ddd'); im=ax.imshow(z,cmap=cmap,norm=BoundaryNorm([-.5,.5,1.5,2.5],3),aspect='auto'); cb=fig.colorbar(im,ax=ax,ticks=[0,1,2]); cb.ax.set_yticklabels(CLASSES)
    ax.set_xticks(range(len(matrix.columns)),matrix.columns,rotation=90,fontsize=7 if len(matrix.columns)>20 else 9); ax.set_yticks(range(len(matrix)),matrix.index,fontsize=7 if len(matrix)>30 else 9); ax.set_title('Checkpoint tahmin uyumu' if agreement else 'Örnek bazında sınıf tahminleri'); fig.tight_layout(); return fig

def tradeoff(a):
    fig,ax=plt.subplots(figsize=(10,5));
    for _,r in a.iterrows():
        ax.scatter(r.gpu_ms,100*r.test_f1,s=35); ax.annotate(NAMES[r.model],(r.gpu_ms,100*r.test_f1),xytext=(4,3),textcoords='offset points',fontsize=8)
    ax.set(xlabel='GPU sınıflandırıcı süresi (ms), 5 seed ort.',ylabel='Test Macro F1 (%)',title='Başarı – gecikme dengesi'); ax.grid(alpha=.2); fig.tight_layout(); return fig

def exports(d):
    m,s,a,n=summarize(d)
    return {'predictions':d,'prediction_matrix':m,'hard_samples_votes':s,'agreement':a,'agreement_shared_n':n}
