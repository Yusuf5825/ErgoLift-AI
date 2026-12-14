"""Academic benchmark page, independent of the user-facing video player."""
import json, hashlib
from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
from ergolift.application.analysis_library import atomic_json
from ergolift.application import decision_page
from model_benchmark import DATA,NAMES,PRIMARY,read_data,representatives,plan,fingerprint,compare
from ergolift.reporting.benchmark_report import aggregate,display,comparison_chart,efficiency_chart,confusion_chart,model_video_summary,pdf_report,data_zip,class_chart,class_metrics


def show(lib,device):
    st.title('Model laboratuvarı')
    st.caption('Dataset V2 · 12 model varyantı · 5 seed · 60 eğitim deneyi')
    required = ('validation_runs.csv', 'test_runs.csv', 'classification_reports.json')
    missing = [name for name in required if not (DATA / name).is_file()]
    if missing:
        st.error('Depo dosyaları eksik — ' + ', '.join(missing))
        return
    if (DATA / 'test_predictions.csv').is_file():
        v, t, p = read_data()
    else:
        v = pd.read_csv(DATA / 'validation_runs.csv')
        t = pd.read_csv(DATA / 'test_runs.csv')
        p = None
        st.info('Özel test tahminleri bu pakette yok. Deney özetleri, eğitim eğrileri ve kendi arşiv videolarınızla karşılaştırma kullanılabilir.')
    a=aggregate(v,t); rep=representatives(v)
    primary=t[(t.model==PRIMARY[0])&(t.seed==PRIMARY[1])].iloc[0]; best=a.loc[a.test_f1.idxmax()]
    x,y,z=st.columns(3); x.metric('Model varyantı',12); y.metric('Ana checkpoint · test F1',f'{100*primary.macro_f1:.2f}%'); z.metric('En yüksek ortalama test F1',f'{100*best.test_f1:.2f}%',help=NAMES[best.model])
    st.info('Ana oynatıcı: GRU + Attention / Angles Only / seed 7. Bu seçim validation ile yapıldı. Diğer modeller yalnızca karşılaştırma içindir.')
    overview,detail,video_tab,diversity,verify=st.tabs(['Deney sonuçları','Model ve ablation ayrıntıları','Video üzerinde modeller','Karar farklılıkları','Checkpoint doğrulama'])
    video=None; video_name=None
    with overview:
        st.subheader('Validation ve test karşılaştırması')
        fig=comparison_chart(a); st.pyplot(fig); plt.close(fig)
        st.caption('5 seed ortalaması ± standart sapma. F1, accuracy, precision ve recall tabloda yüzde cinsindedir. Test 23 video / 2 katılımcı; ham video tespit başarısı değildir.')
        st.dataframe(display(a),hide_index=True,width='stretch')
        if p is not None:
            st.subheader('Her teknik için yakalama oranı (Recall)')
            fig=class_chart(p); st.pyplot(fig); plt.close(fig)
            st.caption('Özellikle Semi-squat için hangi modellerin daha başarılı olduğu burada görülebilir.')
        st.subheader('Hız ve model boyutu')
        fig=efficiency_chart(a); st.pyplot(fig); plt.close(fig)
        st.caption('CPU/GPU: önceki deneyde ölçülen sınıflandırıcı ileri besleme süresi. Pose ve nesne algılama dahil değildir.')
        st.subheader('Validation ile seçilen temsilci checkpoint’ler')
        r=rep.merge(t,on=['model','seed'],suffixes=('_val','_test'))[['model','seed','macro_f1_val','val_loss','macro_f1_test','accuracy_test']].copy(); r[['macro_f1_val','macro_f1_test','accuracy_test']]*=100
        st.dataframe(display(r),hide_index=True,width='stretch')
    with detail:
        st.subheader('Ablation: hangi bileşen neyi değiştiriyor?')
        st.write('No Mask: geçerlilik maskeleri kaldırılır. No Velocity: hız özellikleri kaldırılır. No Knee: diz özellikleri kaldırılır. Angles Only: dört açı ve dört maske. GRU: attention katmanı yok. GRU + Attention: tam girişli referans.')
        ab=a[a.model.isin(['gru_attention','gru','angles_only','no_mask','no_velocity','no_knee'])].copy(); base=float(ab.loc[ab.model=='gru_attention','val_f1'].iloc[0]); ab['validation_delta_pp']=100*(ab.val_f1-base)
        st.dataframe(display(ab[['model','val_f1','val_sd','test_f1','test_sd','params','validation_delta_pp']]),hide_index=True,width='stretch')
        m=st.selectbox('Model',list(NAMES),format_func=NAMES.get,key='bench_model'); default=int(rep.loc[rep.model==m,'seed'].iloc[0]); seeds=sorted(v[v.model==m].seed.astype(int).tolist()); s=st.selectbox('Seed',seeds,index=seeds.index(default),key='bench_seed_'+m)
        q=t[(t.model==m)&(t.seed==s)].iloc[0]; vv=v[(v.model==m)&(v.seed==s)].iloc[0]
        c1,c2,c3,c4=st.columns(4); c1.metric('Validation F1',f'{vv.macro_f1:.2%}'); c2.metric('Test F1',f'{q.macro_f1:.2%}'); c3.metric('Parametre',f'{int(q.parameters):,}'); c4.metric('GPU',f'{q.gpu_ms:.3f} ms')
        left,right=st.columns(2)
        with left:
            if p is None:
                records = json.loads((DATA/'classification_reports.json').read_text(encoding='utf8'))
                matrix = next(x['confusion_matrix'] for x in records if x['model']==m and x['seed']==s)
                labels = ['Squat', 'Semi-squat', 'Stoop']
                st.caption('Karışıklık matrisi · satır gerçek, sütun tahmin')
                st.dataframe(pd.DataFrame(matrix, index=labels, columns=labels))
            else:
                fig=confusion_chart(p,m,s); st.pyplot(fig); plt.close(fig)
        with right:
            reports=json.loads((DATA/'classification_reports.json').read_text(encoding='utf-8')); rr=next(x for x in reports if x['model']==m and x['seed']==s)['classification_report']; st.dataframe(pd.DataFrame({k:rr[k] for k in ['squat','semi_squat','stoop']}).T.round(3),width='stretch')
        hist_path=__import__('model_benchmark').checkpoint_path(m,s).parent/'history.csv'
        if hist_path.exists():
            hist=pd.read_csv(hist_path); st.subheader('Eğitim eğrileri (yerel kayıt)'); cols=[c for c in hist.columns if 'loss' in c.lower() or 'f1' in c.lower() or 'accuracy' in c.lower()];
            for group in ['loss','f1','accuracy']:
                g=[c for c in cols if group in c.lower()]
                if g: st.line_chart(hist.set_index('epoch')[g] if 'epoch' in hist else hist[g])
        else: st.caption('Eğitim geçmişi dosyası yerel deney klasöründe mevcut olduğunda eğriler gösterilir.')
        with st.expander('Tüm seed sonuçları (60 checkpoint)'):
            st.dataframe(display(v),hide_index=True,width='stretch'); st.dataframe(display(t.drop(columns=['checkpoint_sha256'])),hide_index=True,width='stretch')
        with st.expander('Kaynak / kamera / katılımcı kırılımları'):
            if not (DATA/'group_metrics.csv').is_file():
                st.caption('Alt grup kayıtları yalnızca izinli araştırma paketindedir.')
            else:
                g=pd.read_csv(DATA/'group_metrics.csv'); st.dataframe(display(g[(g.model==m)&(g.seed==s)]),hide_index=True,width='stretch'); st.caption('Alt gruplarda bazı sınıflar bulunmayabilir; grup F1 sadece gerçek etiketi mevcut sınıflarda hesaplanmıştır.')
    with video_tab:
        st.subheader('Aynı video, aynı hareketler, farklı sınıflandırıcılar')
        st.write('Arşivdeki iskeletler ve nesne kararları tekrar kullanılır. Yalnızca sınıflandırıcılar çalışır; ana video ve sonuçları değişmez.')
        entries=dict(lib.entries())
        if entries:
            keys=list(entries); current=st.session_state.get('active_video_key'); k=st.selectbox('Arşiv videosu',keys,index=keys.index(current) if current in keys else 0,format_func=lambda k:entries[k]['name']+' · '+entries[k]['created'],key='benchmark_video'); video_name=entries[k]['name']
            all_seeds=st.checkbox('12 temsilci yerine tüm 60 checkpoint’i karşılaştır',value=False)
            jobs=plan(v,t,all_seeds); sig=fingerprint(jobs,device); cache=lib.base/k/f'benchmark_{sig}.json'
            if cache.exists(): video=json.loads(cache.read_text(encoding='utf-8')); st.success('Kayıtlı model karşılaştırması açıldı.')
            if st.button('Modelleri karşılaştır' if video is None else 'Karşılaştırmayı yenile',type='primary'):
                progress=st.progress(0.,text='Sınıflandırıcılar karşılaştırılıyor…')
                try:
                    full,_,_=lib.load(k); video=compare(full,jobs,device,lambda x:progress.progress(x)); atomic_json(cache,video); st.success('Karşılaştırma arşive kaydedildi.')
                except Exception as exc: st.error(f'{type(exc).__name__}: {exc}')
                finally: progress.empty()
            if video is not None:
                st.caption(f"{video['checkpoints']} checkpoint · {video['event_count']} aday · {video['device']}. Gerçek etiket yoksa doğruluk değil, tahmin uyumu gösterilir.")
                d=pd.DataFrame(video['rows']); g=model_video_summary(video['rows'])
                if not g.empty:
                    g=g.assign(agreement_pct=g.agreement*100).drop(columns='agreement'); st.dataframe(display(g),hide_index=True,width='stretch')
                    fig,ax=plt.subplots(figsize=(10,max(3,len(g)*.24))); ax.barh([f'{NAMES[m]} / {s}' for m,s in zip(g.model,g.seed)],g.agreement_pct,color='#287a4d'); ax.set_xlim(0,100); ax.set_xlabel('Ana model ile tahmin uyumu (%) — doğruluk değildir'); ax.invert_yaxis(); fig.tight_layout(); st.pyplot(fig); plt.close(fig)
                if not d.empty:
                    e=st.selectbox('Hareket',list(d.event.unique()),key='bench_event'); sub=d[d.event==e]; st.dataframe(display(sub),hide_index=True,width='stretch')
                    if 'prob_squat' in sub:
                        ssub=sub[sub.status=='ok'];
                        if not ssub.empty: st.bar_chart(ssub.assign(label=[f'{NAMES[m]} / {s}' for m,s in zip(ssub.model,ssub.seed)]).set_index('label')[['prob_squat','prob_semi_squat','prob_stoop']])
                if video['errors']: st.warning('Bazı checkpoint’ler çalışmadı. Eksikler başarı olarak sayılmaz.'); st.dataframe(pd.DataFrame(video['errors']),hide_index=True,width='stretch')
        else: st.info('Video analizi yapıldıktan sonra arşivden seçip karşılaştırabilirsin.')
    with diversity: decision_page.show(v,t,p,video,device)
    with verify: audit_result=decision_page.verification(t,p,device)
    if p is None:
        st.caption('Test örneği bazlı PDF ve ZIP için izinli test tahminleri gereklidir.')
        return
    st.divider(); st.subheader('Rapor ve deney verileri')
    st.caption('PDF; 12 model, 60 checkpoint, sınıf bazlı performans, karşılaştırma grafikleri, temsilci seed confusion matrix’leri ve varsa seçili video tahminleri. CSV ZIP ham ölçümleri içerir.')
    # Generate on demand; invalidate the download when the report scope changes.
    report_sig=hashlib.sha256(json.dumps([video_name,video,audit_result],sort_keys=True,ensure_ascii=False).encode()).hexdigest()
    if st.button('Ayrıntılı PDF raporu hazırla'):
        with st.spinner('Rapor hazırlanıyor…'):
            st.session_state['benchmark_pdf']=pdf_report(v,t,p,video,video_name,audit_result); st.session_state['benchmark_pdf_name']=video_name or 'Dataset V2'; st.session_state['benchmark_pdf_sig']=report_sig
    if st.session_state.get('benchmark_pdf') is not None and st.session_state.get('benchmark_pdf_sig')==report_sig:
        st.caption('Hazırlanan rapor: '+st.session_state['benchmark_pdf_name']); st.download_button('PDF raporu indir',st.session_state['benchmark_pdf'],'ErgoLift_Model_Benchmark.pdf','application/pdf')
    st.download_button('Deney verilerini CSV / JSON ZIP indir',data_zip(video,audit_result),'ErgoLift_Benchmark_Data.zip','application/zip')
