"""Run: python -m streamlit run src/demo_app_v61.py"""
import json, tempfile, hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
from inference_pipeline_v4 import Pipeline, report_all, ANGLES, ROOT
from ergolift.research.batch_demo_audit import discover
from object_detector_v6 import Detector
from inference_pipeline_v61 import verify_video
@st.cache_resource
def load_objects(device): return Detector(device)

st.set_page_config(page_title='ErgoLift AI',layout='wide')
st.title('ErgoLift AI | Final — HOI V6.1')
st.info('Yalnızca nesne hareketiyle desteklenen adaylar kaldırma olarak sayılır. Belirsiz adaylar ayrı gösterilir.')
st.caption('Kişi bazlı takip • Birden fazla hareket • Otomatik segmentasyon • Araştırma prototipi, güvenlik değerlendirmesi değildir.')
@st.cache_resource
def load_pipeline(device,weights): return Pipeline(device,weights)
with st.sidebar:
    device=st.selectbox('Cihaz',['cuda','cpu']); weights=st.text_input('Pose ağırlıkları','yolo26n-pose.pt')
    st.info('Kamera sabit olmalı. yandan veya çapraz açı, başlangıçta ve kaldırmalar arasında en az 0.5 sn dik duruş. Ayak bilekleri görünür olmalı.')
    files=discover(ROOT/'data/demo_validation/development')
    mode=st.radio('Video kaynağı',['Yerel geliştirme videosu','Dosya yükle'])
    local=st.selectbox('Kayıtlı video',files,format_func=lambda p:str(p.relative_to(ROOT)),index=None) if mode=='Yerel geliştirme videosu' else None
    uploaded=st.file_uploader('Video seç',type=['mp4','avi','mov','mkv']) if mode=='Dosya yükle' else None
if local is None and uploaded is None: st.stop()
if local is not None:
    path=local; raw=None; suffix=path.suffix.lower(); fingerprint=hashlib.sha256(f'{path.resolve()}|{path.stat().st_size}|{path.stat().st_mtime_ns}'.encode()).hexdigest()
else:
    raw=uploaded.getvalue(); suffix=Path(uploaded.name).suffix.lower(); fingerprint=hashlib.sha256(raw).hexdigest()
key=(fingerprint,device,weights)
if st.button('Videoyu analiz et',type='primary'):
    st.session_state.pop('analysis',None); st.session_state.pop('key',None)
    progress=st.progress(0,text='Pose çıkarılıyor...')
    try:
        callback=lambda p:progress.progress(p,text=f'Pose çıkarılıyor: %{p*100:.0f}')
        pipe=load_pipeline(device,weights)
        with tempfile.TemporaryDirectory() as tmp:
            posefile=Path(tmp)/'poses.npz'
            if local is not None: path=local
            else:
                path=Path(tmp)/('video'+suffix); path.write_bytes(raw)
            r=pipe.analyze(path,callback,pose_output=posefile)
            progress.progress(1.0,text='Nesne hareketleri doğrulanıyor...')
            verified,tracks=verify_video(path,report_all(r),posefile,load_objects(device),10)
            for person in verified['people']:
                for original,new in zip(r['people'][person['track_id']]['events'],person['events']):
                    original['object_verification']=new['object_verification']
            r['object_seconds']=verified['object_seconds']; r['verification']=verified['verification']
            r['object_tracks']= {str(i):[[f,b.tolist(),c] for f,b,c in v] for i,v in tracks.items()}
            r['total_seconds']+=r['object_seconds']
        st.session_state.analysis=r; st.session_state.key=key; progress.empty()
    except Exception as e: progress.empty(); st.error(str(e))
if st.session_state.get('key')!=key: st.stop()
full=st.session_state.analysis
st.subheader('Kişi takibi')
st.dataframe(pd.DataFrame(full['track_audit']),hide_index=True)
for w in full['warnings']: st.warning(w)
if not full['people']: st.warning('Güvenilir takip bulunamadı.'); st.stop()
st.caption('Track ID, kesin kişi kimliği değildir. Takip koparsa aynı kişi farklı ID alabilir.')
tid=st.selectbox('İncelenecek Track ID',list(full['people']))
r=full['people'][tid]; events=r['events']; accepted=[e for e in events if e['object_verification']['decision']=='lift_supported']
a,b,c=st.columns(3); a.metric('Tamamlanan aday hareket',len(events)); b.metric('Nesneyle desteklenen kaldırma',len(accepted)); c.metric('Analiz süresi',f"{full['total_seconds']:.2f} sn")
for w in r['warnings']: st.warning(w)
if not events: st.warning('Tamamlanmış hareket bulunamadı. Video koşullarını kontrol et.')
left,right=st.columns([1,1]); left.video(str(local) if local is not None else raw,format='video/'+('mp4' if suffix=='.mp4' else 'x-msvideo' if suffix=='.avi' else 'quicktime' if suffix=='.mov' else 'x-matroska')); left.caption('Tarayıcı AVI veya bazı MP4 codec türlerini oynatamayabilir; kare önizlemesi kullanılabilir.')
with right:
    idx=st.slider('İskelet önizleme — kare',0,r['frames']-1,0,key='frame_'+key[0]); t=r['timestamps'][idx]
    def read_frame(p):
        cap=cv2.VideoCapture(str(p)); cap.set(cv2.CAP_PROP_POS_FRAMES,idx); ok,frame=cap.read(); cap.release(); return ok,frame
    if local is not None: ok,frame=read_frame(local)
    else:
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/('video'+suffix); p.write_bytes(raw); ok,frame=read_frame(p)
    if ok:
        k=r['keypoints'][idx]; edges=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
        valid=np.isfinite(k[:,:2]).all(1)&(k[:,2]>=.5)
        for i,j in edges:
            if valid[i] and valid[j]: cv2.line(frame,tuple(k[i,:2].astype(int)),tuple(k[j,:2].astype(int)),(0,255,0),2)
        for i in np.flatnonzero(valid): cv2.circle(frame,tuple(k[i,:2].astype(int)),3,(0,255,255),-1)
        for oid,obs in full['object_tracks'].items():
            for f,b,conf in obs:
                if f==idx:
                    x1,y1,x2,y2=map(int,b); cv2.rectangle(frame,(x1,y1),(x2,y2),(255,180,0),2); cv2.putText(frame,f'Object {oid}',(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,.55,(255,180,0),2)
        status=next((f'Hareket {i+1}' for i,e in enumerate(events) if e['start_frame']<=idx<=e['end_frame']),'Hareket disi')
        cv2.putText(frame,f'{t:.2f}s | {status}',(12,32),cv2.FONT_HERSHEY_SIMPLEX,.8,(0,255,255),2)
        st.image(cv2.cvtColor(frame,cv2.COLOR_BGR2RGB),use_container_width=True)
    else: st.warning('Kare okunamadı.')
st.subheader('Otomatik hareket zaman çizelgesi')
import matplotlib.pyplot as plt
fig,ax=plt.subplots(figsize=(11,2.6)); ax.plot(r['timestamps'],r['score'],label='Hareket skoru')
for i,e in enumerate(events): ax.axvspan(e['start_sec'],e['end_sec'],alpha=.22,color={'lift_supported':'green','lowering_supported':'blue','uncertain':'orange'}[e['object_verification']['decision']]); ax.text(e['start_sec'],ax.get_ylim()[1]*.9,str(i+1))
ax.set_xlabel('Saniye'); ax.legend(); st.pyplot(fig); plt.close(fig)
if events:
    st.dataframe(pd.DataFrame([{'Hareket':i+1,'Başlangıç (sn)':round(e['start_sec'],3),'Bitiş (sn)':round(e['end_sec'],3),'Tahmin':e.get('prediction','—'),'Durum':e['object_verification']['decision']} for i,e in enumerate(events)]),hide_index=True,use_container_width=True)
    i=st.selectbox('Hareket ayrıntısı',range(len(events)),format_func=lambda i:f'Hareket {i+1}'); e=events[i]
    if e['status']=='ok':
        st.subheader(e['prediction'] if e['object_verification']['decision']=='lift_supported' else 'Doğrulanmamış teknik adayı: '+e['prediction']); st.json(e['object_verification']); st.bar_chart(pd.Series(e['probabilities'],name='Softmax olasılığı')); st.caption('Softmax olasılığı kalibre edilmiş güven garantisi değildir.')
        if e['object_verification'].get('temporal_phases'):
            st.info('Aynı nesnede önce yükselme, ardından yerleştirmeyle uyumlu alçalma gözlendi. Tek kaldırma adayı olarak sayılır.')
        x=np.linspace(0,100,60); df=pd.DataFrame(e['angles'],columns=ANGLES,index=x); df.index.name='Hareket ilerlemesi (%)'; st.line_chart(df)
        att=pd.DataFrame({'Attention':e['attention'],'Eşit ağırlık':np.full(60,1/60)},index=x); st.line_chart(att)
        st.dataframe(pd.DataFrame({'Özellik':ANGLES,'Coverage':e['coverage']}),hide_index=True)
    else: st.warning(e.get('error','Pose kalitesi yetersiz; tahmin verilmedi.'))
st.download_button('JSON raporu indir',json.dumps(report_all(full),ensure_ascii=False,indent=2,allow_nan=False),'ergolift_report.json','application/json')
