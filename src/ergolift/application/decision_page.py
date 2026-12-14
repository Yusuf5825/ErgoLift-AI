import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from ergolift.evaluation.decision_analysis import decisions,summarize,heatmap,tradeoff
from ergolift.reporting.benchmark_report import aggregate
from ergolift.evaluation.checkpoint_audit import audit

def panel(d,key):
    if d.empty: st.info('Karşılaştırılabilir doğrulanmış kaldırma bulunamadı.'); return
    m,s,a,n=summarize(d)
    c1,c2,c3=st.columns(3); c1.metric('Örnek',len(m)); c2.metric('Tam fikir birliği',int((s.agreement==1).sum())); c3.metric('Ortalama çoğunluk uyumu',f'{s.agreement.mean():.1%}')
    st.caption('Uyum doğruluk değildir. Eksik tahminler oy sayısına eklenmez. 60 checkpoint aynı örnekleri tekrar değerlendirir; oylar bağımsız değildir.')
    for fig in [heatmap(m),heatmap(a,True)]: st.pyplot(fig); plt.close(fig)
    with st.expander('Ortak değerlendirilen örnek sayısı'): st.dataframe(n)
    st.subheader('Zor örnekler ve oy dağılımı'); st.caption('Referans varsa en düşük doğru tahmin oranı önce gelir; yoksa düşük uyum ve düşük top-2 farkı önce gelir. Entropi 0–1; yüksek değer daha dağınık olasılık demektir.')
    st.dataframe(s.round(3),width='stretch')
    sample=st.selectbox('İncelenecek örnek',list(m.index),key=key); q=d[d['sample']==sample].set_index('checkpoint'); st.bar_chart(q[['prob_squat','prob_semi_squat','prob_stoop']]); st.dataframe(q[[c for c in ['label','truth','margin','entropy','prob_squat','prob_semi_squat','prob_stoop'] if c in q]].round(4),width='stretch')

def show(v,t,p,video,device):
    st.subheader('Karar farklılığı analizi')
    if p is not None:
        mode=st.radio('Checkpoint kapsamı',['12 validation temsilcisi','60 checkpoint'],horizontal=True,key='diversity_scope')
        d=decisions(p,v if mode.startswith('12') else None); panel(d,'test_hard_sample')
    else:
        st.caption('Test uyum matrisi için özel tahminler gerekir. Arşiv karşılaştırması aşağıda gösterilir.')
    a=aggregate(v,t); a['test_minus_val_pp']=100*(a.test_f1-a.val_f1)
    st.subheader('Başarı, hız ve genelleme farkı'); fig=tradeoff(a); st.pyplot(fig); plt.close(fig)
    from model_benchmark import NAMES
    st.dataframe(a.assign(model=a.model.map(NAMES),val_f1_pct=100*a.val_f1,test_f1_pct=100*a.test_f1)[['model','val_f1_pct','test_f1_pct','test_minus_val_pp','gpu_ms','cpu_ms','params']].round(3),hide_index=True)
    st.caption('Test ve validation katılımcıları/veri dağılımları farklıdır; fark tek başına overfitting kanıtı değildir.')
    if video is not None:
        st.subheader('Seçili video — yalnızca nesneyle desteklenen kaldırmalar'); panel(decisions(video['rows'],video=True),'video_hard_sample')

def verification(t,p,device):
    if device == 'cpu':
        st.info('Referans olasılıklar CUDA ile üretildi. CPU üzerinde sayısal farklar görülebilir. Kayıtlı toleransla karşılaştırmak için CUDA seçin.')
    st.subheader('Checkpoint ve test tekrar doğrulaması'); st.caption('Yerel ağırlıklar SHA-256, mimari, giriş ve özellik sırası bakımından kontrol edilir. İsteğe bağlı tekrar çıkarım kayıtlı 23 normalize test örneğini kullanır; ham video veya scaler yeniden üretimi değildir.')
    from model_benchmark import ROOT
    available = p is not None and (ROOT/'data/dataset_v2/normalized/test.npz').is_file()
    replay=st.checkbox('23 test örneğini tüm 60 checkpoint ile yeniden çalıştır',value=available,disabled=not available)
    if st.button('Checkpoint doğrulamasını başlat'):
        bar=st.progress(0.)
        try: st.session_state['checkpoint_audit']=audit(t,p,replay,device,lambda x:bar.progress(x))
        except Exception as e: st.error(f'{type(e).__name__}: {e}')
        finally: bar.empty()
    result=st.session_state.get('checkpoint_audit')
    if result:
        st.json(result['metadata']); d=pd.DataFrame(result['rows']); st.metric('Doğrulanan checkpoint',int((d.status=='verified').sum())); st.dataframe(d,hide_index=True,width='stretch'); st.download_button('Doğrulama CSV indir',d.to_csv(index=False).encode('utf-8-sig'),'checkpoint_audit.csv','text/csv')
    return result
