"""Offline review of cached V5 object evidence, not an annotation input."""
import json
from pathlib import Path
import streamlit as st
import pandas as pd
from ergolift.paths import ROOT
st.set_page_config(page_title='ErgoLift AI | Object verification',layout='wide')
st.title('ErgoLift AI — Nesne doğrulama')
root=Path(st.text_input('V5 analiz klasörü',str(ROOT/'results/demo_v5_audit')))
runs=sorted(root.glob('*/verification_candidates.csv'),reverse=True)
if (root/'verification_candidates.csv').exists(): runs=[root/'verification_candidates.csv']
if not runs: st.info('Önce batch_demo_audit_v5.py çalıştırın.'); st.stop()
run=st.selectbox('Analiz',runs,format_func=lambda p:p.parent.name)
df=pd.read_csv(run); st.dataframe(pd.read_csv(run.parent/'video_summary.csv'),use_container_width=True)
if df.empty: st.stop()
video=st.selectbox('Video',df.video.unique()); sub=df[df.video==video]; st.dataframe(sub.drop(columns=['evidence']),use_container_width=True)
st.caption('Yalnızca lift_supported nesne hareketiyle desteklenen adaydır; diğerleri kesin negatif değildir. Sınıf tahmini güvenlik değerlendirmesi değildir.')
base=Path(st.text_input('Ham video klasörü',str(ROOT/'data/demo_validation/development'))); path=base/video
if path.is_file(): st.video(str(path))
row=st.selectbox('Aday',list(sub.index),format_func=lambda i:f"{sub.loc[i,'start_sec']:.2f}–{sub.loc[i,'end_sec']:.2f} s | {sub.loc[i,'prediction']}")
st.json(json.loads(sub.loc[row,'evidence']))
