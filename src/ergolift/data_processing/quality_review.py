"""Local video review UI. Saves proposals only; never modifies source data."""
import argparse, tkinter as tk
from tkinter import ttk, messagebox
from pathlib import Path
from datetime import datetime, timezone
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk
from ergolift.evaluation.data_quality_audit import ROOT, audit

EDGES=[(5,6),(5,7),(7,9),(6,8),(8,10),(5,11),(6,12),(11,12),(11,13),(13,15),(12,14),(14,16)]
DECISIONS=['approve','review_label','review_action','review_pose','exclude_candidate','uncertain']
FIELDS=['video_id','decision','proposed_label','proposed_start_sec','proposed_end_sec','notes','reviewed_at']
def resolve(root,value):
    s=str(value).replace('\\','/'); p=Path(s)
    if p.exists(): return p
    if '/data/' in s: return root/'data'/s.split('/data/',1)[1]
    return root/p

class Reviewer:
    def __init__(self,win,root):
        self.win=win; self.root=root; self.folder=root/'results/data_quality'; self.folder.mkdir(parents=True,exist_ok=True)
        self.rows=audit(root).reset_index(drop=True); self.dest=self.folder/'review_decisions.csv'
        self.saved={} if not self.dest.exists() else pd.read_csv(self.dest,keep_default_na=False).set_index('video_id').to_dict('index')
        self.cap=None; self.pose=None; self.play=False; self.i=0; self.frame=0; self.updating=False; self.dirty=False
        win.title('ErgoLift AI | Veri kalite inceleme'); win.geometry('1280x820')
        top=ttk.Frame(win); top.pack(fill='x',padx=8,pady=6)
        self.progress=ttk.Label(top); self.progress.pack(side='left')
        self.filter=tk.StringVar(value='pending'); cb=ttk.Combobox(top,textvariable=self.filter,values=['pending','all','flagged','reviewed'],state='readonly',width=12); cb.pack(side='right'); cb.bind('<<ComboboxSelected>>',lambda e:self.refresh())
        self.jump=ttk.Combobox(top,values=self.rows.video_id.tolist(),width=14,state='readonly'); self.jump.pack(side='right',padx=5); self.jump.bind('<<ComboboxSelected>>',lambda e:self.open_id(self.jump.get()))
        body=ttk.Frame(win); body.pack(fill='both',expand=True,padx=8)
        left=ttk.Frame(body); left.pack(side='left',fill='both',expand=True)
        right=ttk.Frame(body,width=360); right.pack(side='right',fill='y',padx=10)
        self.image=ttk.Label(left,anchor='center'); self.image.pack(fill='both',expand=True)
        self.info=ttk.Label(left); self.info.pack(fill='x')
        self.slider=ttk.Scale(left,from_=0,to=1,command=self.seek); self.slider.pack(fill='x')
        controls=ttk.Frame(left); controls.pack(fill='x')
        for label,cmd in [('⏮ Önceki',lambda:self.navigate(-1)),('Oynat / Duraklat',self.toggle),('−1 kare',lambda:self.show(self.frame-1)),('+1 kare',lambda:self.show(self.frame+1)),('Action başı',lambda:self.show(self.a)),('Action sonu',lambda:self.show(self.b)),('Sonraki ⏭',lambda:self.navigate(1))]: ttk.Button(controls,text=label,command=cmd).pack(side='left')
        self.overlay=tk.BooleanVar(value=True); ttk.Checkbutton(left,text='Pose iskeleti (yaklaşık zaman eşlemesi)',variable=self.overlay,command=lambda:self.show(self.frame)).pack(side='left')
        self.speed=tk.StringVar(value='1'); ttk.Combobox(left,textvariable=self.speed,values=['0.25','0.5','1','1.5','2'],width=5,state='readonly').pack(side='left')
        self.meta=ttk.Label(right,wraplength=340,justify='left'); self.meta.pack(anchor='w',pady=8)
        self.reveal=tk.BooleanVar(value=False); ttk.Checkbutton(right,text='Mevcut etiketi ve otomatik uyarıları göster',variable=self.reveal,command=self.update_meta).pack(anchor='w')
        self.details=ttk.Label(right,wraplength=340,justify='left'); self.details.pack(anchor='w',pady=8)
        self.decision=tk.StringVar(value='uncertain'); ttk.Label(right,text='Karar').pack(anchor='w'); ttk.Combobox(right,textvariable=self.decision,values=DECISIONS,state='readonly').pack(fill='x')
        self.label=tk.StringVar(); ttk.Label(right,text='Önerilen etiket (isteğe bağlı)').pack(anchor='w'); ttk.Combobox(right,textvariable=self.label,values=['','squat','semi_squat','stoop','uncertain'],state='readonly').pack(fill='x')
        self.start=tk.StringVar(); self.end=tk.StringVar()
        for title,var in [('Önerilen başlangıç (sn)',self.start),('Önerilen bitiş (sn)',self.end)]:
            ttk.Label(right,text=title).pack(anchor='w'); f=ttk.Frame(right); f.pack(fill='x'); ttk.Entry(f,textvariable=var,width=15).pack(side='left'); ttk.Button(f,text='Şu anki kare',command=lambda v=var:v.set(f'{self.frame/self.fps:.3f}')).pack(side='left')
        ttk.Label(right,text='Not (gerekçe, kişi takibi, hareket evresi)').pack(anchor='w'); self.notes=tk.Text(right,height=6,width=38); self.notes.pack(fill='x')
        ttk.Button(right,text='Kaydet ve sonraki',command=self.save_next).pack(fill='x',pady=8)
        ttk.Button(right,text='Kaydet',command=self.save).pack(fill='x')
        for v in [self.decision,self.label,self.start,self.end]: v.trace_add('write',lambda *a:setattr(self,'dirty',True))
        self.notes.bind('<KeyRelease>',lambda e:setattr(self,'dirty',True)); win.protocol('WM_DELETE_WINDOW',self.close)
        self.refresh(); self.tick()
    def check_dirty(self):
        return not self.dirty or messagebox.askyesno('Kaydedilmedi','Kaydedilmemiş değişiklikleri bırakmak istiyor musun?')
    def refresh(self):
        mode=self.filter.get(); self.queue=[i for i,r in self.rows.iterrows() if mode=='all' or (mode=='pending' and r.video_id not in self.saved) or (mode=='flagged' and r.flag_count>0) or (mode=='reviewed' and r.video_id in self.saved)]
        self.progress.config(text=f'İncelenen: {len(self.saved)}/{len(self.rows)} | Filtre: {len(self.queue)}')
        if self.queue and self.check_dirty(): self.load(self.queue[0])
    def open_id(self,vid):
        if self.check_dirty(): self.load(int(self.rows.index[self.rows.video_id==vid][0]))
    def navigate(self,step,force=False):
        if not force and not self.check_dirty(): return
        if not self.queue: return
        if self.i in self.queue: j=self.queue.index(self.i)+step
        else: j=0
        if 0<=j<len(self.queue): self.load(self.queue[j])
        else: messagebox.showinfo('İnceleme','Bu listenin sonuna ulaştın.')
    def update_meta(self):
        if not hasattr(self,'r'): return
        r=self.r; self.meta.config(text=f'{r.video_id} | {r.subject_id} | {r.source} | {r.camera_type}\nVideo: {r.get("video", "")}\nAction (yaklaşık): {self.a/self.fps:.2f} – {self.b/self.fps:.2f} sn')
        text='Etiket ve uyarılar gizli. Önce videoyu değerlendir.'
        if self.reveal.get():
            text=f'Etiket: {r.label}\nUyarılar: {r["flags"] or "yok"}\nDiz max: {r.get("knee_flexion_max",np.nan):.1f}°\nKalça max: {r.get("hip_flexion_max",np.nan):.1f}°\nGövde max: {r.get("trunk_inclination_max",np.nan):.1f}°\nCoverage: {r.get("resample_coverage",np.nan):.1%}'
        self.details.config(text=text)
    def load(self,i):
        self.play=False; self.i=i; self.r=r=self.rows.iloc[i]; self.jump.set(r.video_id); self.reveal.set(False)
        if self.cap: self.cap.release()
        if self.pose is not None: self.pose.close()
        self.pose=None; self.cap=cv2.VideoCapture(str(resolve(self.root,r.video_path))); self.fps=self.cap.get(cv2.CAP_PROP_FPS) or 30.; self.n=max(1,int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))); self.a=0; self.b=self.n-1; self.has_action=False
        try:
            self.pose=np.load(resolve(self.root,r.action_pose_path),allow_pickle=False); self.k=self.pose['keypoints']; self.t=self.pose['timestamps']; self.t=self.t-self.t[0]
            a,b=int(r.action_start_frame),int(r.action_end_frame); self.a=int(round(self.t[a]*self.fps)); self.b=int(round(self.t[b]*self.fps)); self.has_action=True
        except (AttributeError,ValueError,IndexError,KeyError,OSError):
            self.k=None
            try:
                a,b=float(r.action_start),float(r.action_end)
                if np.isfinite([a,b]).all() and 0<=a<b: self.a=int(a*self.fps); self.b=int(b*self.fps); self.has_action=True
            except (AttributeError,ValueError,TypeError): pass
        self.a=max(0,min(self.a,self.n-1)); self.b=max(self.a,min(self.b,self.n-1)); self.slider.configure(to=max(1,self.n-1)); self.update_meta()
        d=self.saved.get(r.video_id,{}); self.decision.set(d.get('decision','uncertain')); self.label.set(d.get('proposed_label','')); self.start.set(d.get('proposed_start_sec','')); self.end.set(d.get('proposed_end_sec','')); self.notes.delete('1.0','end'); self.notes.insert('1.0',d.get('notes','')); self.dirty=False; self.show(0)
    def show(self,frame):
        self.frame=max(0,min(int(frame),self.n-1)); self.cap.set(cv2.CAP_PROP_POS_FRAMES,self.frame); ok,img=self.cap.read()
        if not ok: self.image.config(image='',text='Video açılamadı / kare okunamadı'); self.play=False; return
        if self.overlay.get() and self.k is not None:
            ix=int(np.argmin(abs(self.t-self.frame/self.fps))); k=self.k[ix]; good=np.isfinite(k).all(axis=1)&(k[:,2]>=.5)
            for a,b in EDGES:
                if good[a] and good[b]: cv2.line(img,tuple(k[a,:2].astype(int)),tuple(k[b,:2].astype(int)),(0,220,0),3)
            for j in np.flatnonzero(good): cv2.circle(img,tuple(k[j,:2].astype(int)),4,(0,220,255),-1)
        text='ACTION' if self.has_action and self.a<=self.frame<=self.b else ('OUTSIDE ACTION' if self.has_action else 'ACTION UNKNOWN')
        cv2.putText(img,text,(15,35),cv2.FONT_HERSHEY_SIMPLEX,.9,(0,230,0) if text=='ACTION' else (0,180,255),2)
        h,w=img.shape[:2]; scale=min(850/w,620/h); img=cv2.resize(img,(max(1,int(w*scale)),max(1,int(h*scale)))); self.photo=ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img,cv2.COLOR_BGR2RGB))); self.image.config(image=self.photo,text='')
        self.info.config(text=f'Kare {self.frame}/{self.n-1} | {self.frame/self.fps:.2f} sn | {text}'); self.updating=True; self.slider.set(self.frame); self.updating=False
    def seek(self,v):
        if not self.updating: self.show(float(v))
    def toggle(self): self.play=not self.play
    def tick(self):
        if self.play:
            if self.frame>=self.n-1: self.play=False
            else: self.show(self.frame+1)
        self.win.after(max(10,int(1000/getattr(self,'fps',30)/float(self.speed.get()))),self.tick)
    def save(self):
        try:
            a,b=self.start.get().strip(),self.end.get().strip()
            if bool(a)!=bool(b): raise ValueError('İki zaman değerini de gir veya boş bırak.')
            if a and not (0<=float(a)<float(b)<=self.n/self.fps+.05): raise ValueError('Geçersiz zaman aralığı.')
            if self.decision.get()!='approve' and not self.notes.get('1.0','end').strip(): raise ValueError('Onay dışındaki kararlar için gerekçe yaz.')
        except ValueError as e: messagebox.showerror('Kontrol',str(e)); return False
        self.saved[self.r.video_id]={'decision':self.decision.get(),'proposed_label':self.label.get(),'proposed_start_sec':a,'proposed_end_sec':b,'notes':self.notes.get('1.0','end').strip(),'reviewed_at':datetime.now(timezone.utc).isoformat()}
        df=pd.DataFrame([{'video_id':k,**v} for k,v in self.saved.items()],columns=FIELDS); temp=self.dest.with_suffix('.tmp'); df.to_csv(temp,index=False,encoding='utf-8-sig'); temp.replace(self.dest); self.dirty=False; self.progress.config(text=f'İncelenen: {len(self.saved)}/{len(self.rows)}'); return True
    def save_next(self):
        if self.save():
            if self.filter.get()=='pending': self.queue=[i for i in self.queue if i!=self.i]; later=[i for i in self.queue if i>self.i]; target=(later or self.queue); self.load(target[0]) if target else messagebox.showinfo('Bitti','Bekleyen video kalmadı.')
            else: self.navigate(1,True)
    def close(self):
        if self.check_dirty(): self.win.destroy()
if __name__=='__main__':
    p=argparse.ArgumentParser(); p.add_argument('--root',type=Path,default=ROOT); args=p.parse_args(); win=tk.Tk(); Reviewer(win,args.root); win.mainloop()
