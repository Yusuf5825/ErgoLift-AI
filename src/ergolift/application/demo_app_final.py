"""Run: python -m streamlit run src/demo_app_final.py"""
import json, tempfile, hashlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components
from ergolift.application.sync_player import encode_browser_video, player_html
from ergolift.reporting import sync_results as figures
import matplotlib.pyplot as plt
from inference_pipeline_v4 import Pipeline, report_all, ANGLES, ROOT
from ergolift.research.batch_demo_audit import discover
from adaptive_detection import AdaptiveDetector
from object_detector_v6 import Detector as BaselineDetector
from inference_pipeline_v61 import verify_video as baseline_verify
from inference_pipeline_adaptive import verify_video
from ergolift.application.analysis_library import Library, digest, identity
from ergolift.application.sync_player import clean
import shutil, os
from ergolift.reporting.technique_art import illustration
from ergolift.application.motion_insights import summarize
st.set_page_config(page_title='ErgoLift AI | Motion Lab',page_icon='🏋️',layout='wide',menu_items={'Get Help':None,'Report a bug':None,'About':None})
st.markdown("""<style>
#MainMenu, [data-testid="stMainMenu"], [data-testid="stToolbar"], [data-testid="stAppDeployButton"]{display:none!important}
.stApp{background:#f4f8f3;color:#17382e} [data-testid="stSidebar"]{background:#e6f0e5} [data-testid="stMetric"]{background:white;border:1px solid #d9e6db;border-radius:16px;padding:16px} .block-container{padding-top:2rem;max-width:1350px} .hero{background:linear-gradient(115deg,#d9f2df,#f8fbef);border:1px solid #c9e4ce;border-radius:24px;padding:26px;display:flex;justify-content:space-between;align-items:center;gap:20px;margin-bottom:18px}.hero h1{font-size:36px;margin:0;color:#174b36}.hero p{color:#426451;margin:8px 0}.eyebrow{font-size:12px;font-weight:800;letter-spacing:2px;color:#287a4d}.hero svg{width:180px;max-width:30%;height:auto} [data-testid="stFileUploaderDropzone"]{border:2px dashed #8ac5a2;background:#edf7ef;border-radius:16px}
</style><div class="hero"><div><div class="eyebrow">ERGOLIFT / MOTION LAB</div><h1>Hareketini keşfet.</h1><p>Yük kaldırma tekniklerini video üzerinden incele.</p><p>Squat · Semi-squat · Stoop</p></div>""" + illustration('semi_squat') + """</div>""",unsafe_allow_html=True)
lib=Library(ROOT/'results'/'video_library')
@st.cache_resource
def load_objects(device,adaptive): return AdaptiveDetector(device) if adaptive else BaselineDetector(device)
@st.cache_resource
def load_pipeline(device,weights): return Pipeline(device,weights)
with st.sidebar:
    st.header('Motion Lab')
    page=st.radio('Sayfa',['Hareket analizi','Model laboratuvarı'],key='motion_page')
    with st.expander('Gelişmiş ayarlar'):
        import torch
        device=st.selectbox('Cihaz',['cuda','cpu'] if torch.cuda.is_available() else ['cpu'])
        weights=st.selectbox('Pose modeli',['yolo26m-pose.pt','yolo26n-pose.pt'],format_func=lambda x:'Ayrıntılı · YOLO26m' if '26m' in x else 'Hızlı · YOLO26n')
        adaptive=st.checkbox('Kişi / el odaklı nesne tespiti',value=True)

if page=='Model laboratuvarı':
    from ergolift.application.benchmark_page import show
    show(lib,device)
    st.stop()

settings=dict(device=device,weights=weights,adaptive=adaptive,sample_fps=10,version='adaptive-library-1')
mode=st.radio('Video kaynağı',['Yeni video yükle','Analiz arşivi','Yerel video'],horizontal=True)
local=None; uploaded=None; saved=None
if mode=='Yeni video yükle':
    uploaded=st.file_uploader('Videonu yükle — analiz otomatik başlar',type=['mp4','avi','mov','mkv'])
elif mode=='Analiz arşivi':
    entries=dict(lib.entries()); saved=st.selectbox('Önceden analiz edilen videolar',list(entries),format_func=lambda k:f"{entries[k]['name']} · {entries[k]['settings']['weights']} · {entries[k]['created']}",index=None)
    if not entries: st.info('Henüz kayıt yok. Bir video yüklediğinde arşive eklenecek.')
else:
    files=discover(ROOT/'data/demo_validation/development'); local=st.selectbox('Yerel video',files,format_func=lambda p:p.name,index=None)
if uploaded is None and local is None and saved is None:
    st.markdown('### Üç teknik, tek analiz')
    cols=st.columns(3)
    for col,title,desc,kind in zip(cols,['Squat','Semi-squat','Stoop'],['Dizlerin daha fazla büküldüğü teknik','Diz ve gövde hareketinin birleştiği teknik','Gövdenin daha fazla öne eğildiği teknik'],['squat','semi_squat','stoop']):
        with col:
            st.markdown(f'<div style="background:white;border:1px solid #d9e6db;border-radius:18px;padding:16px;text-align:center"><div style="max-width:290px;margin:auto">{illustration(kind)}</div><h3>{title}</h3><p>{desc}</p></div>',unsafe_allow_html=True)
    st.stop()
try:
    if saved:
        key=saved; full,meta,source=lib.load(key); st.success('Arşivden açıldı • yeniden analiz yapılmadı.')
    else:
        assets = json.loads((ROOT/'config/artifacts.json').read_text(encoding='utf8'))
        needed = [name for name, spec in assets.items() if spec['group']=='app'
                  and (not name.endswith('-pose.pt') or name == weights)]
        missing = [name for name in needed if not (ROOT/name).is_file()]
        if missing:
            st.warning('Yeni analiz için eksik dosyalar — ' + ', '.join(missing))
            st.code('python tools/artifacts.py --download --group app')
            st.stop()
        raw=uploaded.getvalue() if uploaded is not None else None
        fingerprint=hashlib.sha256(raw).hexdigest() if raw is not None else digest(local)
        key=identity(fingerprint,settings,ROOT)
        # Weight files may be downloaded during the first run; recompute identity afterwards.
        if (lib.base/key/'meta.json').exists():
            full,meta,source=lib.load(key); st.success('Önceden analiz edildi • kayıtlı sonuçlar açıldı.')
        else:
            progress=st.progress(0,text='İskelet ve kişi takibi hazırlanıyor…')
            with tempfile.TemporaryDirectory() as tmp:
                posefile=Path(tmp)/'poses.npz'
                path=local if local is not None else Path(tmp)/('video'+Path(uploaded.name).suffix.lower())
                if raw is not None: path.write_bytes(raw)
                pipe=load_pipeline(device,weights)
                r=pipe.analyze(path,lambda p:progress.progress(min(1.,max(0.,float(p))),text=f'İskelet çıkarılıyor: %{p*100:.0f}'),pose_output=posefile)
                progress.progress(1.0,text='Nesne hareketleri doğrulanıyor…')
                verified,tracks=(verify_video if adaptive else baseline_verify)(path,report_all(r),posefile,load_objects(device,adaptive),10)
                r['pose_weights']=weights; r['adaptive_objects']=adaptive
                for person in verified['people']:
                    for original,new in zip(r['people'][person['track_id']]['events'],person['events']):
                        original['object_verification']=new['object_verification']
                        probs=sorted(original.get('probabilities',{}).values(),reverse=True)
                        original['technique_ambiguous']=bool(len(probs)>1 and (probs[0]<.65 or probs[0]-probs[1]<.20))
                r['object_seconds']=verified['object_seconds']; r['verification']=verified['verification']
                r['object_tracks']={str(i):[[f,b.tolist(),c] for f,b,c in v] for i,v in tracks.items()}
                r['total_seconds']+=r['object_seconds']
                cap=cv2.VideoCapture(str(path)); r['source_width']=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)); r['source_height']=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)); cap.release()
                key=identity(fingerprint,settings,ROOT)
                lib.save(key,path,uploaded.name if uploaded is not None else local.name,settings,r,fingerprint)
            progress.empty(); full,meta,source=lib.load(key); st.success('Analiz tamamlandı ve arşive kaydedildi.')
except Exception as exc:
    st.error(f'{type(exc).__name__}: {exc}'); st.stop()
st.session_state['active_video_key']=key
st.caption(f"{meta['name']} · {meta['settings']['weights']} · {full['frames']/full['fps']:.1f} sn · {meta['created']}")
# A genuine still from the selected recording, not a stock or synthetic result.
with st.expander('Video bilgileri ve önizleme'):
    cap=cv2.VideoCapture(str(source)); ok,frame=cap.read(); cap.release()
    if ok: st.image(cv2.cvtColor(cv2.resize(frame,(480,max(1,round(frame.shape[0]*480/frame.shape[1])))),cv2.COLOR_BGR2RGB),caption='Videodan ilk kare',width=480)
    st.write(meta['settings'])
if not full['people']: st.warning('Güvenilir kişi takibi bulunamadı. Sonuç arşivde saklandı.'); st.stop()
playpath=lib.base/key/'playback.mp4'
st.session_state.playback=None
try:
    if not playpath.exists():
        with st.spinner('Tarayıcı uyumlu video hazırlanıyor (bir kez)…'):
            target=playpath.with_name('playback.tmp.mp4')
            count,rate=encode_browser_video(source,target,full['fps'])
            if count!=full['frames'] or abs(rate-full['fps'])>.05: raise ValueError('Kare sayısı veya FPS eşleşmedi.')
            os.replace(target,playpath)
    st.session_state.playback=playpath.read_bytes()
except Exception as exc:
    st.error(str(exc)); st.button('Video dönüşümünü tekrar dene')
all_events=[(tid,e) for tid,p in full['people'].items() for e in p['events']]
def decision(e): return e['object_verification']['decision']
labels={'lift_supported':'Kaldırma','lowering_supported':'İndirme','uncertain':'Belirsiz'}
names={'squat':'Squat','semi_squat':'Semi-squat','stoop':'Stoop'}
playback,summary,technical=st.tabs(['▶ Video ve canlı grafikler','Analiz sonuçları','Teknik ayrıntılar'])
with playback:
    if st.session_state.get('playback') is not None:
        components.html(player_html(st.session_state.playback,full,full['source_width'],full['source_height']),height=960,scrolling=True)
        st.download_button('Uyumlu MP4 indir (ham görüntü)',st.session_state.playback,'ergolift_playback.mp4','video/mp4')
with summary:
    a,b,c,d=st.columns(4)
    a.metric('Kaldırma',sum(decision(e)=='lift_supported' for _,e in all_events)); b.metric('İndirme',sum(decision(e)=='lowering_supported' for _,e in all_events)); c.metric('Belirsiz',sum(decision(e)=='uncertain' for _,e in all_events)); d.metric('Analiz süresi',f"{full['total_seconds']:.2f} sn")
    insights=summarize(full)
    st.subheader('Hareket özeti')
    u,v,w=st.columns(3)
    u.metric('Kaldırma / video dakikası',f"{insights['rate']:.1f}")
    v.metric('Ortalama kaldırma hareketi',f"{insights['mean']:.2f} sn" if insights['mean'] is not None else '—')
    w.metric('Kaldırma hareketi bulunan süre',f"%{insights['share']:.1f}")
    st.progress(min(1.,max(0.,insights['share']/100)),text=f"{insights['active']:.1f} / {insights['duration']:.1f} sn video zamanı")
    with st.expander('Kaldırma süreleri ve açı ölçümleri'):
        if insights['rows']:
            detail_df=pd.DataFrame(insights['rows'])
            st.dataframe(detail_df,hide_index=True,width='stretch')
            st.download_button('Hareket ölçümlerini CSV indir',detail_df.to_csv(index=False).encode('utf-8-sig'),'ergolift_motion_measurements.csv','text/csv')
        else: st.info('Doğrulanan kaldırma bulunamadı.')
        st.caption('Açılar 2B görüntüden hesaplanan örneklenmiş en yüksek değerlerdir. Süre, hareket adayının başlangıç ve bitişini kapsar.')
    rows=[{'Track ID':tid,'Başlangıç (sn)':round(e['start_sec'],2),'Bitiş (sn)':round(e['end_sec'],2),'Durum':labels[decision(e)],'Kaldırma tekniği':('Teknik belirsiz (Squat / Semi-squat)' if e.get('technique_ambiguous') and set(sorted(e.get('probabilities',{}),key=e['probabilities'].get,reverse=True)[:2])=={'squat','semi_squat'} else 'Teknik belirsiz' if e.get('technique_ambiguous') else names.get(e.get('prediction'),'Belirsiz')) if decision(e)=='lift_supported' else '—'} for tid,e in all_events]
    st.dataframe(pd.DataFrame(rows),hide_index=True,width='stretch')
    counts={names[k]:sum(decision(e)=='lift_supported' and not e.get('technique_ambiguous') and e.get('prediction')==k for _,e in all_events) for k in names}
    counts['Teknik belirsiz']=sum(decision(e)=='lift_supported' and (e.get('technique_ambiguous') or e.get('prediction') not in names) for _,e in all_events)
    st.subheader('Tüm video — hareket zaman çizelgesi')
    fig=figures.timeline(full); st.pyplot(fig); plt.close(fig)
    st.subheader('Doğrulanan kaldırmaların teknik dağılımı')
    fig=figures.class_counts(counts); st.pyplot(fig); plt.close(fig)
    st.download_button('Sonuç tablosu CSV',pd.DataFrame(rows).to_csv(index=False).encode('utf-8-sig'),'ergolift_summary.csv','text/csv')
    st.download_button('JSON raporu indir',json.dumps(clean(report_all(full)),ensure_ascii=False,indent=2,allow_nan=False),'ergolift_report.json','application/json')
with technical:
    def open_benchmark():
        st.session_state['motion_page']='Model laboratuvarı'
    st.button('Model laboratuvarı ve benchmark sonuçları',on_click=open_benchmark)
    with st.expander('Analiz kapsamı ve yöntem bilgileri'):
        st.write('Sabit kamera, yandan veya çapraz açı önerilir. Tüm vücut ve yük görünür olmalıdır. Ayarlar değişirse ayrı analiz kaydedilir.')
        st.write('Bu uygulama kaldırma tekniğini sınıflandırır; ergonomik risk, yük ağırlığı veya yaralanma olasılığı ölçmez. Çizimler temsilidir; sınıf kararı sabit açısal eşiklerle verilmez.')
        st.write('Kaldırma sıklığı tüm video süresine göre hesaplanır. Hareket süresi, doğrulanan adayın tamamıdır; yük altında kalma süresi değildir. Örtüşen aralıklar video süresinde bir kez sayılır. Takip kimliği gerçek kişi kimliği değildir.')
    st.dataframe(pd.DataFrame(full['track_audit']),hide_index=True)
    for w in full['warnings']: st.warning(w)
    if all_events:
        i=st.selectbox('Hareket ayrıntısı',range(len(all_events)),format_func=lambda i:f"ID {all_events[i][0]} · {all_events[i][1]['start_sec']:.2f} sn · {labels[decision(all_events[i][1])]}")
        tid,e=all_events[i]
        if e['status']=='ok':
            left,right=st.columns(2)
            with left:
                st.subheader('Sınıf olasılıkları')
                fig=figures.probabilities(e); st.pyplot(fig); plt.close(fig)
                if e.get('technique_ambiguous'): st.warning('Teknik tahmini kararsız: sınıf olasılıkları birbirine yakın veya maksimum olasılık düşük. Etiket değiştirilmedi.')
                st.caption('Softmax olasılığı kalibre güven veya gerçek kaldırma doğrulaması değildir.')
            with right:
                st.subheader('Temporal Attention')
                fig=figures.attention(e); st.pyplot(fig); plt.close(fig)
                st.caption('Hareketin tamamına ait sonuç grafiği; nedensel açıklama değildir.')
            with st.expander('Özellik kapsamı (Coverage)'):
                st.dataframe(pd.DataFrame({'Özellik':ANGLES,'Coverage (%)':np.asarray(e['coverage'])*100}),hide_index=True)
        else: st.warning(e.get('error','Pose kalitesi yetersiz.'))
        st.subheader('Nesne hareket yörüngesi')
        fig=figures.trajectory(e,full); st.pyplot(fig); plt.close(fig)
        st.caption('Y ekseni ters çevrilmiştir. Yeşil/mavi gölgeler gözlenen yön kanıtını gösterir; iz kaybı olan aralıklar birleştirilmez.')
        with st.expander('Nesne doğrulama kanıtları (JSON)'): st.json(e['object_verification'])
