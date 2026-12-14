"""Shared academic figures and downloadable PDF. Existing results, never synthetic."""
import io,json,textwrap,zipfile
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from model_benchmark import NAMES,DATA,PRIMARY,CLASSES,representatives


def aggregate(v,t):
    a=v.groupby('model').agg(val_f1=('macro_f1','mean'),val_sd=('macro_f1','std'),train_s=('training_seconds','mean'),val_loss=('val_loss','mean'))
    b=t.groupby('model').agg(test_f1=('macro_f1','mean'),test_sd=('macro_f1','std'),accuracy=('accuracy','mean'),precision=('precision','mean'),recall=('recall','mean'),test_loss=('loss','mean'),params=('parameters','first'),cpu_ms=('cpu_ms','mean'),gpu_ms=('gpu_ms','mean'),size_kib=('checkpoint_bytes',lambda x:x.mean()/1024))
    return a.join(b).loc[list(NAMES)].reset_index()

def display(df):
    d=df.copy()
    if 'model' in d: d['model']=d.model.map(NAMES).fillna(d.model)
    for c in ['val_f1','val_sd','test_f1','test_sd','accuracy','precision','recall','macro_f1']:
        if c in d: d[c]=d[c]*100
    return d.round(3)

def comparison_chart(a):
    fig,ax=plt.subplots(figsize=(10,5.7)); y=np.arange(len(a)); labels=[NAMES[m] for m in a.model]
    ax.barh(y-.18,100*a.val_f1,.34,xerr=100*a.val_sd,color='#8ac5a2',label='Validation',capsize=2)
    ax.barh(y+.18,100*a.test_f1,.34,xerr=100*a.test_sd,color='#287a4d',label='Test',capsize=2)
    ax.set_yticks(y,labels); ax.invert_yaxis(); ax.set_xlim(0,115); ax.set_xlabel('Macro F1 (%) — ortalama ± std (5 seed)'); ax.legend(loc='lower right'); ax.grid(axis='x',alpha=.2); fig.tight_layout(); return fig

def efficiency_chart(a):
    fig,axs=plt.subplots(1,2,figsize=(11,5.5)); y=np.arange(len(a)); labels=[NAMES[m] for m in a.model]
    for ax in axs: ax.set_yticks(y,labels); ax.invert_yaxis(); ax.grid(axis='x',alpha=.2)
    axs[0].barh(y,a.params,color='#287a4d'); axs[0].set_xlabel('Parametre sayısı'); axs[0].set_xscale('log')
    axs[1].barh(y-.18,a.cpu_ms,.34,label='CPU',color='#527ca5'); axs[1].barh(y+.18,a.gpu_ms,.34,label='GPU',color='#287a4d'); axs[1].set_xlabel('Sınıflandırıcı (ms)'); axs[1].legend(); fig.tight_layout(); return fig

def confusion_chart(p,model,seed):
    q=p[(p.model==model)&(p.seed==seed)]; m=np.zeros((3,3),int)
    for a,b in zip(q.y_true,q.y_pred): m[int(a),int(b)]+=1
    fig,ax=plt.subplots(figsize=(4.5,3.7)); ax.imshow(m,cmap='Greens',vmin=0,vmax=max(1,m.max()));
    for i in range(3):
        for j in range(3): ax.text(j,i,str(m[i,j]),ha='center',va='center',color='white' if m[i,j]>m.max()*.6 else '#17382e')
    ax.set_xticks(range(3),CLASSES,rotation=20); ax.set_yticks(range(3),CLASSES); ax.set_xlabel('Tahmin'); ax.set_ylabel('Gerçek'); ax.set_title(f'{NAMES[model]} · seed {seed}'); fig.tight_layout(); return fig

def class_metrics(p):
    rows=[]
    for (m,s),g in p.groupby(['model','seed']):
        for i,c in enumerate(CLASSES):
            tp=int(((g.y_true==i)&(g.y_pred==i)).sum()); fp=int(((g.y_true!=i)&(g.y_pred==i)).sum()); fn=int(((g.y_true==i)&(g.y_pred!=i)).sum())
            rows.append(dict(model=m,seed=s,technique=c,precision=tp/max(1,tp+fp),recall=tp/max(1,tp+fn),f1=2*tp/max(1,2*tp+fp+fn),support=tp+fn))
    return pd.DataFrame(rows)

def class_chart(p):
    d=class_metrics(p).groupby(['model','technique']).recall.mean().unstack().loc[list(NAMES),CLASSES]; fig,ax=plt.subplots(figsize=(10,6)); y=np.arange(len(d));
    for i,(c,color) in enumerate(zip(CLASSES,['#287a4d','#ca852c','#527ca5'])): ax.barh(y+(i-1)*.23,100*d[c],.22,label=c,color=color)
    ax.set_yticks(y,[NAMES[m] for m in d.index]); ax.invert_yaxis(); ax.set_xlim(0,105); ax.set_xlabel('Test Recall (%) — 5 seed ortalaması'); ax.legend(loc='lower right'); ax.grid(axis='x',alpha=.2); fig.tight_layout(); return fig

def model_video_summary(rows):
    d=pd.DataFrame(rows)
    if d.empty or 'prediction' not in d: return pd.DataFrame()
    d=d[(d.status=='ok')&(d.verification=='lift_supported')].copy()
    if d.empty: return pd.DataFrame()
    d['agreement']=d.prediction==d.primary_prediction
    return d.groupby(['model','seed'],sort=False).agg(events=('event','size'),squat=('prediction',lambda s:(s=='squat').sum()),semi_squat=('prediction',lambda s:(s=='semi_squat').sum()),stoop=('prediction',lambda s:(s=='stoop').sum()),agreement=('agreement','mean'),median_ms=('median_ms','median')).reset_index()

def pdf_report(v,t,p,video=None,video_name=None,audit_result=None):
    """Landscape A4 pages; separate reference experiment and video predictions."""
    buf=io.BytesIO(); a=aggregate(v,t)
    def text_page(pdf,title,lines):
        fig=plt.figure(figsize=(11.7,8.3),facecolor='white'); fig.text(.07,.92,'ERGOLIFT  /  MOTION LAB',fontsize=12,color='#287a4d',weight='bold'); fig.text(.07,.86,title,fontsize=23,color='#17382e',weight='bold'); y=.77
        for line in lines:
            for s in textwrap.wrap(line,110): fig.text(.07,y,s,fontsize=11,color='#17382e'); y-=.036
            y-=.025
        pdf.savefig(fig); plt.close(fig)
    def table_pages(pdf,title,df,cols=None,chunk=18):
        d=df if cols is None else df[cols]
        for start in range(0,len(d),chunk):
            part=d.iloc[start:start+chunk].copy(); fig,ax=plt.subplots(figsize=(11.7,8.3)); ax.axis('off'); fig.text(.06,.94,title+f'  |  {start+1}–{start+len(part)} / {len(d)}',fontsize=16,color='#17382e',weight='bold');
            part=part.astype(object).where(pd.notna(part),'—').astype(str)
            widths=np.array([2.35 if c=='model' else 4.5 if c=='error' else 1.55 if c in ('verification','prediction','status','event') else 1 for c in part.columns],float); widths/=widths.sum()
            for i,c in enumerate(part.columns):
                maxchars=max(8,int(105*widths[i])); part[c]=part[c].map(lambda x:'\n'.join(textwrap.wrap(x,maxchars,break_long_words=True,break_on_hyphens=False)))
            labels=['\n'.join(textwrap.wrap(c.replace('_',' '),max(8,int(105*widths[i])))) for i,c in enumerate(part.columns)]
            table=ax.table(cellText=part.values,colLabels=labels,colWidths=widths,loc='upper center',cellLoc='center',bbox=[-.06,.07,1.12,.83]); table.auto_set_font_size(False); table.set_fontsize(7.5 if len(part.columns)>8 else 8.5)
            for (r,c),cell in table.get_celld().items():
                cell.set_edgecolor('#d9e6db'); cell.set_facecolor('#287a4d' if r==0 else '#edf7ef' if r%2 else 'white'); cell.get_text().set_color('white' if r==0 else '#17382e')
            pdf.savefig(fig); plt.close(fig)
    with PdfPages(buf) as pdf:
        primary=t[(t.model==PRIMARY[0])&(t.seed==PRIMARY[1])].iloc[0]; best=a.loc[a.test_f1.idxmax()]; rep=representatives(v)
        text_page(pdf,'Model karşılaştırma raporu',[
            'Dataset V2: 151 video; train 106, validation 22, test 23. Katılımcı bazlı ayrım; testte iki katılımcı. 12 model varyantı × 5 seed = 60 checkpoint.',
            'Ana model: GRU + Temporal Attention, Angles Only (4 açı + 4 geçerlilik maskesi), seed 7. Validation sonuçlarıyla seçildi; test sonucuna göre yeniden seçim yapılmadı.',
            f'Ana checkpoint: test Macro F1 %{primary.macro_f1*100:.2f}, accuracy %{primary.accuracy*100:.2f}, {int(primary.parameters):,} parametre. Test kümesi küçük; bu sonuç ham video veya genel kullanım doğruluğu değildir.',
            f'Beş seed ortalaması en yüksek test F1: {NAMES[best.model]} (%{best.test_f1*100:.2f}). Bu sonradan gözlenen karşılaştırma, ana modeli değiştirme gerekçesi değildir.',
            'Ablation: No Mask, No Velocity, No Knee ve Angles Only giriş özelliklerini sınar; GRU ile GRU + Attention karşılaştırması dikkat katmanını değerlendirir.',
            'Macro F1 sınıf bazlı F1 ortalamasıdır. Std, beş seed arasındaki örnek standart sapmasıdır. CPU/GPU süreleri yalnızca sınıflandırıcıya aittir. 60 × 23 tahmin bağımsız 1380 video değildir.',
            'Kaynak: Dataset V2 validation_runs.csv, test_runs.csv, test_predictions.csv ve kayıtlı deney raporları.'])
        for fig in [comparison_chart(a),efficiency_chart(a),class_chart(p)]: pdf.savefig(fig); plt.close(fig)
        d=display(a); table_pages(pdf,'Performans: ortalama / std (%)',d,['model','val_f1','val_sd','test_f1','test_sd','accuracy','precision','recall'])
        table_pages(pdf,'Model maliyeti ve kayıp',d,['model','params','size_kib','cpu_ms','gpu_ms','train_s','val_loss','test_loss'])
        cm=class_metrics(p).groupby(['model','technique'],sort=False)[['precision','recall','f1']].mean().reset_index(); cm['f1']*=100; table_pages(pdf,'Sınıf bazında test performansı (%) — 5 seed',display(cm))
        for m,s in zip(rep.model,rep.seed):
            fig=confusion_chart(p,m,int(s)); pdf.savefig(fig); plt.close(fig)
        x=display(v[['model','seed','accuracy','macro_f1','val_loss','best_epoch','training_seconds']]); table_pages(pdf,'Validation — tüm 60 checkpoint',x)
        x=display(t[['model','seed','accuracy','precision','recall','macro_f1','loss','cpu_ms','gpu_ms']]); table_pages(pdf,'Test — tüm 60 checkpoint',x)
        if video is not None:
            text_page(pdf,'Seçili video: model karşılaştırması',[
                str(video_name or 'Arşiv videosu'),f"{video['checkpoints']} checkpoint planlandı, {video['event_count']} hareket adayı, cihaz: {video['device']}.",
                'Pose, hareket sınırları ve nesne doğrulaması tüm modeller için aynıdır. Yeniden YOLO çalıştırılmaz. Ana oynatıcı yalnızca önceden seçilmiş modelin sonuçlarını gösterir.',
                'Manuel referans etiketleri yoksa bu sayfa doğruluk ölçmez. Model uyumu ve olasılıklar, gerçek doğruluğun yerine geçmez. Süreler 10 ileri beslemenin medyanıdır.'])
            d=model_video_summary(video['rows']);
            if not d.empty: table_pages(pdf,'Nesneyle desteklenen kaldırmalar',display(d.assign(agreement=d.agreement*100)))
            d=pd.DataFrame(video['rows']);
            if not d.empty:
                cols=[c for c in ['model','seed','event','verification','status','prediction','prob_squat','prob_semi_squat','prob_stoop'] if c in d]; table_pages(pdf,'Hareket bazında tüm tahminler',display(d),cols)
            if video['errors']: table_pages(pdf,'Eksik / başarısız checkpoint',pd.DataFrame(video['errors']).assign(error=lambda d:d.error.str.slice(0,180)),chunk=8)
        from ergolift.evaluation.decision_analysis import decisions,summarize,heatmap,tradeoff
        text_page(pdf,'Karar farklılığı analizi', ['12 validation temsilcisi ve 60 checkpoint aynı 23 test videosunda karşılaştırılır. Oylar bağımsız değildir. Uyum doğruluk değildir. Entropi 0–1, top-2 farkı 0–1 aralığındadır.', 'Zor örnekler gerçek etiket varsa doğru tahmin oranına, yoksa uyuma göre sıralanır. Eksik tahminler oy sayısına dahil edilmez.'])
        for title,dd in [('12 temsilci',decisions(p,v)),('60 checkpoint',decisions(p))]+([('Seçili video',decisions(video['rows'],video=True))] if video else []):
            if dd.empty: continue
            mm,ss,aa,nn=summarize(dd)
            for fig in [heatmap(mm),heatmap(aa,True)]:
                fig.suptitle(title,fontsize=11); pdf.savefig(fig); plt.close(fig)
            table_pages(pdf,title+' — zor örnekler / oylar',ss.reset_index().round(3),chunk=15)
        fig=tradeoff(a); pdf.savefig(fig); plt.close(fig)
        gap=a.assign(test_minus_val_pp=100*(a.test_f1-a.val_f1)); table_pages(pdf,'Validation – test farkı (yüzde puan)',display(gap[['model','val_f1','test_f1','test_minus_val_pp']]))
        if audit_result:
            text_page(pdf,'Yerel checkpoint doğrulaması',[str(k)+': '+str(val) for k,val in audit_result['metadata'].items()])
            ad=pd.DataFrame(audit_result['rows']); cols=[c for c in ['model','seed','status','input_size','input_features','replay_status','matched_labels','max_probability_delta'] if c in ad]; table_pages(pdf,'Checkpoint doğrulama',display(ad[cols]))
    return buf.getvalue()

def data_zip(video=None,audit_result=None):
    b=io.BytesIO()
    with zipfile.ZipFile(b,'w',zipfile.ZIP_DEFLATED) as z:
        for p in DATA.iterdir():
            if p.is_file(): z.write(p,p.name)
        if video is not None:
            z.writestr('video_model_predictions.csv',pd.DataFrame(video['rows']).to_csv(index=False)); z.writestr('video_model_errors.csv',pd.DataFrame(video['errors']).to_csv(index=False))
        from ergolift.evaluation.decision_analysis import decisions,exports
        v=pd.read_csv(DATA/'validation_runs.csv'); p=pd.read_csv(DATA/'test_predictions.csv')
        for prefix,d in [('test_12',decisions(p,v)),('test_60',decisions(p))]+([('video',decisions(video['rows'],video=True))] if video else []):
            if not d.empty:
                for name,table in exports(d).items(): z.writestr(f'{prefix}_{name}.csv',table.to_csv())
        if audit_result: z.writestr('checkpoint_audit.json',json.dumps(audit_result,ensure_ascii=False,indent=2))
    return b.getvalue()
