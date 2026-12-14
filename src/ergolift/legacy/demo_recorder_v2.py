"""ErgoLift demo capture UI. Raw video + planned per-person labels, not time annotations."""
import csv
import json
import os
import queue
import re
import threading
import time
import uuid
from collections import deque
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox, filedialog
import cv2
from PIL import Image, ImageTk

from ergolift.paths import ROOT
LABELS = ('squat', 'semi_squat', 'stoop', 'incomplete', 'empty_squat', 'walking', 'arm_movement', 'idle', 'other')
FIELDS = ['video_id','video_path','split','session','camera_type','scenario','person_count','persons_json','planned_lift_count','notes','requested_fps','measured_fps','frames','capture_duration_s','width','height','queue_drops','max_gap_s','quality_status','created_at']


# Display labels only: persistent identifiers remain exactly as in V1.
TR = dict(development='Geliştirme verisi', independent_test='Bağımsız test verisi',
          multi_person='Çoklu kişi verisi', side='Tam yandan (90°)',
          oblique='Çapraz (45°)', front='Önden', rear='Arkadan', mixed='Karışık açılar',
          same_as_camera='Genel kamera açısıyla aynı', single_action='Tek kaldırma',
          multi_action='Çoklu kaldırma', negative_samples='Kaldırma olmayan örnekler',
          edge_cases='Zorlayıcı / eksik hareket', simultaneous='Eş zamanlı kaldırma',
          asynchronous='Farklı zamanlarda kaldırma', occlusion='Görüş kapanması',
          cooperative_lifting='Ortak kutu kaldırma', squat='Squat - Çömelerek',
          semi_squat='Semi-squat - Yarı çömelerek', stoop='Stoop - Eğilerek',
          incomplete='Tamamlanmamış kaldırma', empty_squat='Yüksüz çömelme',
          walking='Yürüme', arm_movement='Kol hareketi', idle='Bekleme', other='Diğer')
EN = {v:k for k,v in TR.items()}
def display(value): return TR.get(value,value)
def canonical(value): return EN.get(value,value)

CONTROLS = {
    'auto_exposure': ('Otomatik pozlama', 'CAP_PROP_AUTO_EXPOSURE'),
    'exposure': ('Pozlama (sürücü birimi)', 'CAP_PROP_EXPOSURE'),
    'brightness': ('Parlaklık', 'CAP_PROP_BRIGHTNESS'),
    'gain': ('Gain / Kazanç', 'CAP_PROP_GAIN'),
    'contrast': ('Kontrast', 'CAP_PROP_CONTRAST'),
    'gamma': ('Gamma', 'CAP_PROP_GAMMA'),
    'saturation': ('Renk doygunluğu', 'CAP_PROP_SATURATION'),
    'sharpness': ('Keskinlik', 'CAP_PROP_SHARPNESS'),
    'backlight': ('Arka ışık telafisi', 'CAP_PROP_BACKLIGHT'),
    'auto_wb': ('Otomatik beyaz dengesi', 'CAP_PROP_AUTO_WB'),
    'wb': ('Beyaz dengesi (K)', 'CAP_PROP_WB_TEMPERATURE'),
}

def camera_read(cap):
    return {k:float(cap.get(getattr(cv2,prop))) for k,(_,prop) in CONTROLS.items() if hasattr(cv2,prop)}

def camera_apply(cap, values):
    # Auto modes must be applied before their manual counterparts.
    results={}
    for key, (_,prop) in CONTROLS.items():
        if key not in values: continue
        if not hasattr(cv2,prop): results[key]='OpenCV özelliği yok'; continue
        try:
            v=float(values[key])
            if not __import__('math').isfinite(v): raise ValueError('Sonlu sayı gerekli')
            ok=cap.set(getattr(cv2,prop),v)
            actual=cap.get(getattr(cv2,prop))
            results[key]=f'{"Kabul edildi" if ok else "Sürücü reddetti"}; okunan: {actual:g}'
        except Exception as e: results[key]=str(e)
    return results


def parse_people(rows):
    people = []
    for i, (subject, view, position, sequence) in enumerate(rows, 1):
        subject = subject.strip()
        if not re.fullmatch(r'[A-Za-z0-9_-]+', subject):
            raise ValueError(f'Kişi {i}: geçerli katılımcı ID girin.')
        actions = [s.strip() for s in sequence.split('|') if s.strip()]
        if any(a not in LABELS for a in actions):
            raise ValueError(f'Kişi {i}: geçersiz hareket.')
        people.append(dict(person_id=f'person_{i}', subject_id=subject, facing_view=view,
                           position=position.strip(), action_sequence=actions))
    if len({p['subject_id'] for p in people}) != len(people):
        raise ValueError('Aynı videoda katılımcı ID değerleri farklı olmalı.')
    return people


def atomic_json(path, data):
    tmp = path.with_suffix('.json.tmp')
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def append_csv(path, fields, rows):
    with path.open('a', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if f.tell() == 0: w.writeheader()
        w.writerows(rows)


class Capture:
    def __init__(self, camera, width, height, fps, codec):
        self.cap = cv2.VideoCapture(camera, cv2.CAP_DSHOW if os.name == 'nt' else cv2.CAP_ANY)
        if not self.cap.isOpened():
            self.cap.release(); raise RuntimeError('Kamera açılamadı.')
        if codec != 'auto': self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*codec))
        for k,v in [(cv2.CAP_PROP_FRAME_WIDTH,width),(cv2.CAP_PROP_FRAME_HEIGHT,height),(cv2.CAP_PROP_FPS,fps)]: self.cap.set(k,v)
        self.lock = threading.Lock(); self.stop = threading.Event()
        self.latest = None; self.recent = deque(maxlen=90); self.job = None; self.error = None
        self.controls = queue.Queue(); self.control_results = queue.Queue()
        self.initial_controls = camera_read(self.cap)
        self.thread = threading.Thread(target=self.run, daemon=True); self.thread.start()

    def run(self):
        while not self.stop.is_set():
            try:
                cmd, values = self.controls.get_nowait()
                if cmd == 'native':
                    ok = self.cap.set(cv2.CAP_PROP_SETTINGS, 1)
                    report = {'panel': 'Sürücü paneli çağrıldı.' if ok else 'Sürücü paneli desteklenmiyor olabilir.'}
                elif cmd == 'apply': report = camera_apply(self.cap, values)
                else: report = {}
                self.control_results.put((camera_read(self.cap), report))
            except queue.Empty: pass
            except Exception as e: self.control_results.put(({}, {'error':str(e)}))
            ok, frame = self.cap.read(); t = time.perf_counter()
            if not ok:
                if not self.stop.is_set(): self.error = 'Kamera kare okuyamadı.'
                self.finish(); break
            with self.lock:
                self.latest = frame; self.recent.append(t)
                j = self.job
                if j is None or j['done'].is_set(): continue
                if t >= j['deadline']:
                    j['done'].set(); continue
                j['captured'] += 1
                try: j['queue'].put_nowait((t, frame))
                except queue.Full: j['drops'] += 1

    def begin(self, path, fps, duration):
        with self.lock:
            if self.latest is None: raise RuntimeError('Henüz kamera karesi yok.')
            h,w = self.latest.shape[:2]
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), fps, (w,h))
        if not writer.isOpened(): writer.release(); raise RuntimeError('AVI kodlayıcı açılamadı.')
        j = dict(path=path, size=(w,h), queue=queue.Queue(maxsize=48), done=threading.Event(), times=[], drops=0, captured=0, error=None, deadline=float('inf'))
        def write():
            try:
                while not j['done'].is_set() or not j['queue'].empty():
                    try: t, frame = j['queue'].get(timeout=.05)
                    except queue.Empty: continue
                    if frame.shape[:2] != (h,w): raise RuntimeError('Kamera çözünürlüğü kayıt sırasında değişti.')
                    writer.write(frame); j['times'].append(t)
            except Exception as e: j['error']=str(e); j['done'].set()
            finally: writer.release()
        j['worker'] = threading.Thread(target=write, daemon=True); j['worker'].start()
        with self.lock:
            j['deadline'] = time.perf_counter()+duration if duration else float('inf')
            self.job = j
        return j

    def finish(self):
        with self.lock:
            if self.job: self.job['done'].set()

    def close(self):
        self.finish(); self.stop.set(); self.thread.join(timeout=2); self.cap.release()


def save_recording(job, meta, root):
    if job['error']: raise RuntimeError(job['error'])
    times = job['times']; n = len(times)
    if n < 2: raise RuntimeError('Kayıt çok kısa; en az iki kare gerekli.')
    span = times[-1]-times[0]; fps = (n-1)/span
    gap = max(b-a for a,b in zip(times,times[1:]))
    w,h = job['size']; requested = meta['requested_fps']
    folder = root / meta['split'] / meta['scenario']; folder.mkdir(parents=True, exist_ok=True)
    dest = folder / f"{meta['video_id']}.mp4"
    tmp = folder / f"{meta['video_id']}.partial.mp4"
    if dest.exists(): raise FileExistsError(dest)
    r = cv2.VideoCapture(str(job['path'])); writer = cv2.VideoWriter(str(tmp),cv2.VideoWriter_fourcc(*'mp4v'),fps,(w,h))
    count=0
    try:
        if not r.isOpened() or not writer.isOpened(): raise RuntimeError('MP4 dönüştürme açılamadı.')
        while True:
            ok, frame=r.read()
            if not ok: break
            writer.write(frame); count+=1
        if count != n: raise RuntimeError(f'Kare sayısı uyuşmuyor: {count}/{n}')
    finally: r.release(); writer.release()
    check=cv2.VideoCapture(str(tmp)); decoded=0
    try:
        while check.read()[0]: decoded+=1
    finally: check.release()
    if decoded != n: raise RuntimeError(f'MP4 doğrulama hatası: {decoded}/{n}')
    os.replace(tmp,dest)
    with dest.with_suffix('.timestamps.csv').open('w',newline='',encoding='utf-8') as f:
        cw=csv.writer(f); cw.writerow(['frame','elapsed_s','video_time_s']); cw.writerows((i,round(t-times[0],6),round(i/fps,6)) for i,t in enumerate(times))
    meta.update(video_path=dest.relative_to(root).as_posix(), measured_fps=round(fps,3), frames=n, capture_duration_s=round(span,3), width=w,height=h,queue_drops=job['drops'],max_gap_s=round(gap,6),quality_status='ok' if abs(fps-requested)<=requested*.05 and job['drops']==0 and gap<=2.5/requested and (w,h)==tuple(meta['requested_size']) else 'review')
    atomic_json(dest.with_suffix('.json'),meta)
    row={k:meta.get(k,'') for k in FIELDS}; row['persons_json']=json.dumps(meta['persons'],ensure_ascii=False)
    append_csv(root/'demo_metadata.csv',FIELDS,[row])
    actions=[]
    for p in meta['persons']:
        for i,label in enumerate(p['action_sequence'],1):
            actions.append(dict(video_id=meta['video_id'],person_id=p['person_id'],subject_id=p['subject_id'],order=i,planned_label=label,start_sec='',end_sec='',annotation_status='pending'))
    append_csv(root/'planned_actions.csv',['video_id','person_id','subject_id','order','planned_label','start_sec','end_sec','annotation_status'],actions)
    job['path'].unlink(missing_ok=True)
    return dest,meta


class App:
    def __init__(self, win):
        self.win=win; win.title('ErgoLift AI | Demo Recorder V2'); win.geometry('1360x850'); win.minsize(950,650)
        self.cap=None; self.job=None; self.state='idle'; self.deadline=0; self.events=queue.Queue(); self.rows=[]; self.last_path=None
        self.light_window=None; self.control_pending=False; self.control_snapshot={}; self.profile_path=ROOT/'demo_camera_profiles.json'
        self.root=ROOT/'data/demo_validation'; self.root.mkdir(parents=True,exist_ok=True)
        self.vars={k:tk.StringVar(value=display(v)) for k,v in dict(camera='1',resolution='1920x1080',fps='30',codec='YUY2',duration='30',countdown='5',split='development',session='s02',view='side',scenario='multi_action',persons='1',notes='').items()}
        self.status=tk.StringVar(value='Kamerayı açın.'); self.rate=tk.StringVar(value='Kamera kapalı'); self.path_text=tk.StringVar(value=str(self.root))
        outer=ttk.Frame(win,padding=10); outer.pack(fill='both',expand=True)
        left=ttk.Frame(outer); left.pack(side='left',fill='both',expand=True)
        self.preview=ttk.Label(left, text='Kamera önizlemesi',anchor='center'); self.preview.pack(fill='both',expand=True)
        ttk.Label(left,textvariable=self.rate).pack(); ttk.Label(left,textvariable=self.status,wraplength=650).pack(pady=8)
        buttons=ttk.Frame(left); buttons.pack(fill='x')
        for name,fn in [('Kamerayı aç',self.open_camera),('Kamerayı kapat',self.close_camera),('Başlat (F9)',self.start),('Bitir (F10)',self.finish),('Kaydet',self.save),('Sil',self.discard),('Son videoyu aç',self.play)]: ttk.Button(buttons,text=name,command=fn).pack(side='left',padx=2)
        right=ttk.Frame(outer,width=450); right.pack(side='right',fill='y',padx=(12,0))
        canvas=tk.Canvas(right,width=440,highlightthickness=0); scroll=ttk.Scrollbar(right,orient='vertical',command=canvas.yview); scroll.pack(side='right',fill='y'); canvas.pack(side='left',fill='y'); canvas.configure(yscrollcommand=scroll.set)
        panel=ttk.Frame(canvas,padding=4); canvas.create_window((0,0),window=panel,anchor='nw',width=430); panel.bind('<Configure>',lambda e:canvas.configure(scrollregion=canvas.bbox('all')))
        def wheel(e):
            x,y=canvas.winfo_pointerxy()
            if canvas.winfo_rootx()<=x<canvas.winfo_rootx()+canvas.winfo_width() and canvas.winfo_rooty()<=y<canvas.winfo_rooty()+canvas.winfo_height(): canvas.yview_scroll(-int(e.delta/120),'units')
        win.bind_all('<MouseWheel>',wheel,add='+')
        def field(parent,name,key,choices=None):
            f=ttk.Frame(parent); f.pack(fill='x',pady=2); ttk.Label(f,text=name,width=20).pack(side='left'); widget=ttk.Combobox(f,textvariable=self.vars[key],values=tuple(map(display,choices)),state='readonly',width=24) if choices else ttk.Entry(f,textvariable=self.vars[key],width=26); widget.pack(side='left',fill='x',expand=True); return widget
        cam=ttk.LabelFrame(panel,text='Kamera ve kayıt',padding=6); cam.pack(fill='x')
        for name,key,choices in [('Kamera ID','camera',None),('Çözünürlük','resolution',('1920x1080','1280x720','640x480')),('FPS','fps',('15','25','30','60')),('Kamera formatı','codec',('YUY2','MJPG','auto')),('Süre (0=manuel)','duration',None),('Geri sayım (sn)','countdown',None)]: field(cam,name,key,choices)
        ttk.Button(cam,text='Görüntü ve ışık ayarları…',command=self.light_panel).pack(fill='x',pady=5)
        ds=ttk.LabelFrame(panel,text='Video bilgileri',padding=6); ds.pack(fill='x',pady=5)
        for name,key,choices in [('Veri bölümü','split',('development','independent_test','multi_person')),('Oturum','session',None),('Kamera açısı','view',('side','oblique','front','rear','mixed')),('Senaryo','scenario',('single_action','multi_action','negative_samples','edge_cases','simultaneous','asynchronous','occlusion','cooperative_lifting')),('Kişi sayısı','persons',('1','2','3','4','5','6'))]:
            widget=field(ds,name,key,choices)
            if key=='persons': widget.bind('<<ComboboxSelected>>',lambda e:self.build_people())
        ttk.Label(ds,text='Not (ortam, kıyafet, kutular, eşzamanlılık)').pack(anchor='w'); ttk.Entry(ds,textvariable=self.vars['notes']).pack(fill='x')
        ttk.Button(ds,text='Kayıt klasörünü seç',command=self.choose_root).pack(anchor='w'); ttk.Label(ds,textvariable=self.path_text,wraplength=390).pack(anchor='w')
        self.people=ttk.LabelFrame(panel,text='Kişiler ve hareket sıraları',padding=6); self.people.pack(fill='x'); self.build_people()
        ttk.Label(panel,text='Sıralar planlanan/gözlenen etiketlerdir; zaman damgaları daha sonra eklenir. Kayıt bitince Kaydet öncesi düzeltilebilir.',wraplength=400).pack(pady=6)
        win.bind('<F9>',lambda e:self.start()); win.bind('<F10>',lambda e:self.finish()); win.protocol('WM_DELETE_WINDOW',self.quit); self.tick()

    def refresh_light_fields(self, values):
        if self.light_window is None or not self.light_window.winfo_exists(): return
        for key, var in self.light_vars.items():
            if key in values: var.set(f'{values[key]:g}')

    def send_control(self, cmd, values=None):
        if not self.cap or self.cap.error or self.state!='idle' or self.control_pending:
            messagebox.showinfo('Kamera','Kamera açık ve kayıt kapalı olmalı; mevcut ayar işlemi bitmeli.'); return
        self.control_pending=True
        self.light_status.set('Sürücü işlemi devam ediyor. Panel açıldıysa kapatınca önizleme devam eder.')
        self.cap.controls.put((cmd,values or {}))

    def apply_light(self, key):
        try: value=float(self.light_vars[key].get().replace(',','.'))
        except ValueError: messagebox.showerror('Ayar','Geçerli sayı girin.'); return
        self.send_control('apply',{key:value})

    def profile_key(self):
        return '|'.join(map(str,self.settings))

    def save_light_profile(self):
        if not self.cap or self.state!='idle' or self.control_pending: return
        try:
            profiles=json.loads(self.profile_path.read_text(encoding='utf-8')) if self.profile_path.exists() else {}
            profiles[self.profile_key()]=self.control_snapshot
            atomic_json(self.profile_path,profiles); self.light_status.set('Okunan kamera ayarları ayrı profil dosyasına kaydedildi.')
        except Exception as e: messagebox.showerror('Profil',str(e))

    def load_light_profile(self):
        if not self.cap: return
        try:
            values=json.loads(self.profile_path.read_text(encoding='utf-8'))[self.profile_key()]
            self.send_control('apply',values)
        except Exception as e: messagebox.showerror('Profil',f'Bu kamera/mod için profil bulunamadı: {e}')

    def light_panel(self):
        if self.light_window is not None and self.light_window.winfo_exists():
            self.light_window.lift(); return
        window=self.light_window=tk.Toplevel(self.win); window.title('Görüntü ve ışık ayarları'); window.geometry('570x710')
        panel=ttk.Frame(window,padding=12); panel.pack(fill='both',expand=True)
        ttk.Label(panel,text='Önce kamerayı aç. Değerler sürücüye göre değişir. Her değişiklikten sonra okunan değer gösterilir; 0 tek başına destek kanıtı değildir.',wraplength=530).pack(fill='x',pady=5)
        self.light_vars={}; self.light_status=tk.StringVar(value='Kamera sürücüsü destekliyorsa ayar uygulanır.')
        for key,(label,prop) in CONTROLS.items():
            row=ttk.Frame(panel); row.pack(fill='x',pady=2)
            ttk.Label(row,text=label,width=26).pack(side='left')
            var=self.light_vars[key]=tk.StringVar(value='')
            ttk.Entry(row,textvariable=var,width=12).pack(side='left',padx=3)
            ttk.Button(row,text='Uygula',command=lambda k=key:self.apply_light(k)).pack(side='left')
        ttk.Label(panel,text='Windows DirectShow: otomatik pozlama için sürücü panelini tercih et. Manuel pozlamada -6 ≈ 1/64 sn olabilir; değerler donanıma bağlıdır. Parlaklık ve gain değerlerini küçük adımlarla değiştir.',wraplength=530).pack(fill='x',pady=8)
        for text,fn in [('Kamera sürücü ayarları (Windows)',lambda:self.send_control('native')),('Değerleri yeniden oku',lambda:self.send_control('read')),('Kamera açılış değerlerine dön',lambda:self.send_control('apply',self.cap.initial_controls if self.cap else {})),('Profili kaydet',self.save_light_profile),('Kayıtlı profili yükle',self.load_light_profile)]:
            ttk.Button(panel,text=text,command=fn).pack(fill='x',pady=2)
        ttk.Label(panel,textvariable=self.light_status,wraplength=530,justify='left').pack(fill='x',pady=6)
        self.refresh_light_fields(self.control_snapshot)
        if self.cap and self.state=='idle' and not self.control_pending: self.send_control('read')

    def build_people(self):
        old=[(a.get(),b.get(),c.get(),list(d.get(0,'end'))) for a,b,c,d in self.rows]
        for w in self.people.winfo_children(): w.destroy()
        self.rows=[]
        for i in range(int(self.vars['persons'].get())):
            f=ttk.LabelFrame(self.people,text=f'Kişi {i+1}',padding=5); f.pack(fill='x',pady=3)
            values=old[i] if i<len(old) else ('', display('same_as_camera'), '', [])
            a,b,c=[tk.StringVar(value=x) for x in values[:3]]
            for label,var,choices in [('Katılımcı ID',a,None),('Kişiye göre açı',b,('same_as_camera','side','oblique','front','rear','mixed')),('Konum (sol/sağ)',c,None)]:
                line=ttk.Frame(f); line.pack(fill='x'); ttk.Label(line,text=label,width=18).pack(side='left'); (ttk.Combobox(line,textvariable=var,values=tuple(map(display,choices)),state='readonly',width=20) if choices else ttk.Entry(line,textvariable=var)).pack(fill='x',expand=True)
            box=tk.Listbox(f,height=4,exportselection=False); box.pack(fill='x')
            for v in values[3]: box.insert('end',v)
            line=ttk.Frame(f); line.pack(fill='x'); label=tk.StringVar(value=display('squat')); ttk.Combobox(line,textvariable=label,values=tuple(map(display,LABELS)),state='readonly',width=22).pack(side='left')
            ttk.Button(line,text='+ Ekle',command=lambda b=box,v=label:b.insert('end',v.get())).pack(side='left')
            ttk.Button(line,text='Sil',width=4,command=lambda b=box:self.remove(b)).pack(side='left')
            ttk.Button(line,text='↑',width=3,command=lambda b=box:self.move(b,-1)).pack(side='left'); ttk.Button(line,text='↓',width=3,command=lambda b=box:self.move(b,1)).pack(side='left')
            self.rows.append((a,b,c,box))
    @staticmethod
    def remove(box):
        if box.curselection(): box.delete(box.curselection()[0])
    @staticmethod
    def move(box,delta):
        if not box.curselection(): return
        i=box.curselection()[0]; j=i+delta
        if 0<=j<box.size():
            v=box.get(i); box.delete(i); box.insert(j,v); box.selection_set(j)
    def choose_root(self):
        if self.state!='idle': return
        p=filedialog.askdirectory(initialdir=self.root)
        if p: self.root=Path(p); self.path_text.set(p)
    def camera_settings(self):
        w,h=map(int,self.vars['resolution'].get().split('x')); fps=int(self.vars['fps'].get()); return int(self.vars['camera'].get()),w,h,fps,self.vars['codec'].get()
    def open_camera(self):
        if self.state!='idle': return
        if self.control_pending: return
        self.close_camera()
        try:
            self.settings=self.camera_settings(); self.cap=Capture(*self.settings); self.control_snapshot=dict(self.cap.initial_controls); self.status.set('Kamera hazır; kayıt için F9.')
            if self.light_window is not None and self.light_window.winfo_exists(): self.refresh_light_fields(self.control_snapshot)
        except Exception as e: messagebox.showerror('Kamera',str(e))
    def close_camera(self):
        if self.state!='idle': return
        if self.control_pending: return
        if self.cap: self.cap.close(); self.cap=None
        self.preview.configure(image='',text='Kamera kapalı'); self.rate.set('Kamera kapalı')
    def metadata(self):
        v={k:canonical(x.get()) if k in ('split','view','scenario') else x.get() for k,x in self.vars.items()}; people=parse_people([(a.get(),canonical(b.get()),c.get(),'|'.join(map(canonical,d.get(0,'end')))) for a,b,c,d in self.rows])
        for p in people:
            if p['facing_view']=='same_as_camera': p['facing_view']=v['view']
        return dict(split=v['split'],session=v['session'],camera_type=v['view'],scenario=v['scenario'],person_count=len(people),persons=people,planned_lift_count=sum(a in LABELS[:3] for p in people for a in p['action_sequence']),notes=v['notes'],requested_fps=self.settings[3],requested_size=list(self.settings[1:3]))
    def start(self):
        if self.state!='idle' or self.control_pending: return
        try:
            if not self.cap or self.cap.error: raise RuntimeError('Önce kamerayı açın.')
            self.metadata(); duration=float(self.vars['duration'].get()); countdown=float(self.vars['countdown'].get())
            if not 0<=duration<=3600 or not 0<=countdown<=120: raise ValueError('Süre veya geri sayım geçersiz.')
            self.duration=duration; self.deadline=time.perf_counter()+countdown; self.state='countdown'
        except Exception as e: messagebox.showerror('Kayıt',str(e))
    def begin(self):
        try:
            self.video_id=f'demo_{datetime.now():%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}'
            pending=self.root/'_pending'; pending.mkdir(parents=True,exist_ok=True)
            self.job=self.cap.begin(pending/f'{self.video_id}.avi',self.settings[3],self.duration); self.started=time.perf_counter(); self.state='recording'; self.win.bell()
        except Exception as e: self.state='idle'; messagebox.showerror('Kayıt',str(e))
    def finish(self):
        if self.state=='countdown': self.state='idle'; self.status.set('Geri sayım iptal edildi.')
        elif self.state=='recording': self.cap.finish()
    def save(self):
        if self.state!='review': return
        try:
            meta=self.metadata(); meta.update(video_id=self.video_id,created_at=datetime.now().isoformat(timespec='seconds'))
            # Keep recovery metadata even if conversion fails.
            atomic_json(self.job['path'].with_suffix('.json'),meta)
        except Exception as e: messagebox.showerror('Metadata',str(e)); return
        self.state='saving'; job=self.job; root=self.root
        def worker():
            try: self.events.put(('saved',save_recording(job,meta,root)))
            except Exception as e: self.events.put(('error',str(e)))
        threading.Thread(target=worker,daemon=True).start()
    def discard(self):
        if self.state!='review': return
        if messagebox.askyesno('Sil','Geçici kayıt silinsin mi?'):
            self.job['path'].unlink(missing_ok=True); self.job['path'].with_suffix('.json').unlink(missing_ok=True); self.job=None; self.state='idle'; self.status.set('Kayıt silindi.')
    def play(self):
        path=self.job['path'] if self.state=='review' and self.job else self.last_path
        if path and os.name=='nt': os.startfile(str(path))
        elif path: self.status.set(str(path))
    def tick(self):
        now=time.perf_counter()
        if self.cap:
            try:
                values,report=self.cap.control_results.get_nowait(); self.control_pending=False
                if values: self.control_snapshot=values; self.refresh_light_fields(values)
                if report and self.light_window is not None and self.light_window.winfo_exists():
                    self.light_status.set('\n'.join(f'{CONTROLS.get(k,(k,))[0]}: {v}' for k,v in report.items()))
            except queue.Empty: pass
            with self.cap.lock: frame=self.cap.latest; recent=list(self.cap.recent)
            if frame is not None:
                h,w=frame.shape[:2]; pw=max(320,min(880,self.preview.winfo_width())); ph=max(200,min(680,self.preview.winfo_height())); scale=min(pw/w,ph/h)
                img=cv2.resize(frame,(max(1,int(w*scale)),max(1,int(h*scale)))); photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))); self.preview.configure(image=photo,text=''); self.preview.image=photo
                rate=(len(recent)-1)/(recent[-1]-recent[0]) if len(recent)>1 and recent[-1]>recent[0] else 0; luma=cv2.cvtColor(img,cv2.COLOR_BGR2GRAY); center=luma[luma.shape[0]//4:3*luma.shape[0]//4,luma.shape[1]//4:3*luma.shape[1]//4]; self.rate.set(f'{w} × {h} | Canlı FPS: {rate:.1f} | Işık (merkez): {center.mean():.0f}/255')
        if self.state=='countdown':
            self.status.set(f'Başlıyor: {max(0,self.deadline-now):.1f} sn')
            if now>=self.deadline: self.begin()
        elif self.state=='recording':
            self.status.set(f'● REC {now-self.started:.1f} sn | Kuyruk kaybı: {self.job["drops"]} | F10: bitir')
            if self.job['done'].is_set(): self.state='finishing'; self.win.bell()
        elif self.state=='finishing':
            self.status.set('Kayıt tamponu tamamlanıyor...')
            if not self.job['worker'].is_alive(): self.state='review'; self.status.set(f'{len(self.job["times"])} kare | Etiketleri kontrol et, Kaydet veya Sil. Son videoyu aç ile izle. {self.job["error"] or ""}')
        elif self.state=='saving': self.status.set('MP4 dönüştürülüyor ve doğrulanıyor...')
        try:
            kind,data=self.events.get_nowait()
            if kind=='saved':
                self.last_path,meta=data; self.job['path'].with_suffix('.json').unlink(missing_ok=True); self.job=None; self.state='idle'; self.status.set(f'Kaydedildi: {self.last_path.name} | {meta["measured_fps"]} FPS | {meta["quality_status"]}')
            else: self.state='review'; messagebox.showerror('Kaydetme hatası',data+'\nGeçici AVI korunuyor.')
        except queue.Empty: pass
        self.win.after(65,self.tick)
    def quit(self):
        if self.control_pending:
            messagebox.showwarning('Kamera','Önce kamera ayar işleminin bitmesini bekleyin. Sürücü penceresi açıksa kapatın.'); return
        if self.state!='idle':
            messagebox.showwarning('Kayıt','Önce kaydı bitirin, kaydedin veya silin.'); return
        self.close_camera(); self.win.destroy()

if __name__=='__main__':
    window=tk.Tk(); App(window); window.mainloop()
