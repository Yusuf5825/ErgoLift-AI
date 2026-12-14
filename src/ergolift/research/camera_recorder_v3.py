from ergolift.paths import ROOT as PROJECT_ROOT
"""ErgoLift: timed capture, audible cues, post-capture labeling (Windows)."""
import argparse
import csv
import time
import subprocess
import threading
import queue
from collections import deque
from pathlib import Path
from datetime import datetime
import cv2

LABELS = {ord('1'): 'squat', ord('2'): 'semi_squat', ord('3'): 'stoop'}
FIELDS = ['video_path','subject_id','camera_type','session','intended_label','requested_fps','measured_fps','frames','capture_duration_s','width','height','quality_status']


def announce(start):
    """Distinct audible tones, followed by Windows speech when available."""
    def worker():
        try:
            import winsound
            for hz in ([880, 1320] if start else [1320, 660]):
                winsound.Beep(hz, 170)
        except Exception:
            print('\a', end='', flush=True)
        phrase = 'Kayit basladi' if start else 'Kayit bitti'
        try:
            script = ("Add-Type -AssemblyName System.Speech; "
                      "$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
                      "$v = $s.GetInstalledVoices() | Where-Object {$_.VoiceInfo.Culture.Name -like 'tr-*'} | Select-Object -First 1; "
                      "if ($v) {$s.SelectVoice($v.VoiceInfo.Name)}; "
                      f"$s.Speak('{phrase}')")
            subprocess.run(['powershell.exe','-NoProfile','-Command',script],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                           creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0), timeout=10)
        except Exception:
            pass
    threading.Thread(target=worker, daemon=True).start()


class Capture:
    def __init__(self, cap, seconds, fps, pending):
        self.cap, self.seconds, self.fps, self.pending = cap, seconds, fps, pending
        self.lock = threading.Lock()
        self.stop = threading.Event()
        self.latest = None
        self.recent = deque(maxlen=180)
        self.job = None
        self.thread = threading.Thread(target=self.run, daemon=True)
        self.thread.start()

    def run(self):
        while not self.stop.is_set():
            ok, frame = self.cap.read()
            t = time.perf_counter()
            if not ok:
                self.stop.set(); break
            with self.lock:
                self.latest = frame
                self.recent.append(t)
                j = self.job
                if j is None or j['done'].is_set(): continue
                if t >= j['end']:
                    j['done'].set(); announce(False); continue
                j['captured'] += 1
                try: j['queue'].put_nowait((t, frame))
                except queue.Full: j['dropped'] += 1

    def begin(self, path, size):
        j = dict(path=path, size=size, queue=queue.Queue(maxsize=48), done=threading.Event(),
                 times=[], captured=0, dropped=0, error=None, end=float('inf'))
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'MJPG'), self.fps, size)
        if not writer.isOpened():
            writer.release(); raise RuntimeError('MJPG writer unavailable')
        def write():
            try:
                while not j['done'].is_set() or not j['queue'].empty():
                    try: t, frame = j['queue'].get(timeout=.05)
                    except queue.Empty: continue
                    writer.write(frame); j['times'].append(t)
            except Exception as e:
                j['error'] = str(e); j['done'].set()
            finally: writer.release()
        j['worker'] = threading.Thread(target=write)
        j['worker'].start()
        with self.lock:
            j['end'] = time.perf_counter() + self.seconds
            self.job = j
        announce(True)
        return j

    def cancel(self, j):
        with self.lock:
            j['done'].set(); self.job = None
        j['worker'].join()
        j['path'].unlink(missing_ok=True)


def convert(j, dest, fps):
    # Offline encoding: no impact on camera acquisition. CFR uses actual average FPS.
    reader = cv2.VideoCapture(str(j['path']))
    writer = cv2.VideoWriter(str(dest), cv2.VideoWriter_fourcc(*'mp4v'), fps, j['size'])
    n = 0
    try:
        if not reader.isOpened() or not writer.isOpened(): raise RuntimeError('Video conversion unavailable')
        while True:
            ok, frame = reader.read()
            if not ok: break
            writer.write(frame); n += 1
        if n != len(j['times']): raise RuntimeError(f'Frame count mismatch: {n} vs {len(j["times"])}')
    finally:
        reader.release(); writer.release()
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--camera', type=int, default=1)
    p.add_argument('--fps', type=int, default=30)
    p.add_argument('--width', type=int, default=1920)
    p.add_argument('--height', type=int, default=1080)
    p.add_argument('--subject', default='p02')
    p.add_argument('--view', choices=['side','oblique'], default='oblique')
    p.add_argument('--session', default='s01')
    p.add_argument('--seconds', type=float, default=9)
    p.add_argument('--countdown', type=float, default=5)
    p.add_argument('--output', type=Path, default=PROJECT_ROOT/'data/raw/custom_videos')
    p.add_argument('--settings', action='store_true')
    a = p.parse_args()
    if not all(x.isalnum() for x in (a.subject,a.session)) or min(a.fps,a.width,a.height,a.seconds)<=0 or a.countdown<0: p.error('Invalid settings')
    a.output=a.output.resolve(); a.output.mkdir(parents=True,exist_ok=True)
    pending=a.output/'_pending'; pending.mkdir(exist_ok=True)
    manifest=a.output/'capture_manifest.csv'
    counts={label:0 for label in LABELS.values()}
    if manifest.exists():
        with manifest.open(encoding='utf-8-sig',newline='') as f:
            for row in csv.DictReader(f):
                if row.get('intended_label') in counts: counts[row['intended_label']]+=1
    cap=cv2.VideoCapture(a.camera,cv2.CAP_DSHOW)
    if not cap.isOpened(): cap.release(); raise RuntimeError('Camera not found')
    for prop,val in [(cv2.CAP_PROP_FOURCC,cv2.VideoWriter_fourcc(*'YUY2')),(cv2.CAP_PROP_FRAME_WIDTH,a.width),(cv2.CAP_PROP_FRAME_HEIGHT,a.height),(cv2.CAP_PROP_FPS,a.fps)]: cap.set(prop,val)
    if a.settings: cap.set(cv2.CAP_PROP_SETTINGS,1)
    print('Negotiated:',cap.get(cv2.CAP_PROP_FRAME_WIDTH),cap.get(cv2.CAP_PROP_FRAME_HEIGHT),cap.get(cv2.CAP_PROP_FPS),flush=True)
    c=Capture(cap,a.seconds,a.fps,pending)
    state='idle'; job=None; deadline=0; message='Ready - R Record'; last_preview=0
    try:
        while not c.stop.is_set():
            now=time.perf_counter()
            with c.lock:
                frame=c.latest; recent=list(c.recent)
            if frame is None: time.sleep(.01); continue
            h,w=frame.shape[:2]
            if state=='countdown' and now>=deadline:
                path=pending/f'{a.subject}_{a.session}_{a.view}_{datetime.now():%Y%m%d_%H%M%S_%f}.avi'
                job=c.begin(path,(w,h)); state='recording'; print('REC',flush=True)
            if state=='recording' and job['done'].is_set():
                state='finishing'; message='Recording ended - finishing buffer'
            if state=='finishing' and not job['worker'].is_alive():
                times=job['times']; span=times[-1]-times[0] if len(times)>1 else 0
                measured=(len(times)-1)/span if span>0 else 0
                print(f'Capture: {job["captured"]} | Written: {len(times)} | Queue drops: {job["dropped"]} | Actual FPS: {measured:.2f}',flush=True)
                state='label'; message=f'{measured:.1f} FPS | Drops {job["dropped"]} | 1/2/3 label or X'
                if job['error']: message='Writer error - X discard'; print(job['error'],flush=True)
            if now-last_preview>=1/15:
                preview=cv2.resize(frame,(960,540))
                rate=(len(recent)-1)/max(recent[-1]-recent[0],.001) if len(recent)>1 else 0
                lines=[f'{w}x{h} | Capture {rate:.1f} FPS',f'Squat {counts["squat"]} | Semi {counts["semi_squat"]} | Stoop {counts["stoop"]}',
                       f'{state.upper()} {max(0,(job["end"] if state=="recording" else deadline)-now):.1f}s' if state in ('countdown','recording') else message,
                       'R Record | X Discard | Q Quit']
                for i,line in enumerate(lines): cv2.putText(preview,line,(12,28+i*28),cv2.FONT_HERSHEY_SIMPLEX,.65,(0,255,255),2)
                cv2.imshow('ErgoLift Recorder V3',preview); last_preview=now
            key=cv2.waitKey(1)&255
            if key in (ord('q'),27):
                if state in ('recording','finishing','label'): message='Finish or discard first (X)'; continue
                break
            if key==ord('r') and state=='idle': state='countdown'; deadline=now+a.countdown
            elif key==ord('x') and state!='idle':
                if job is not None: c.cancel(job); job=None
                state='idle'; message='Discarded - R Record'
            elif key in LABELS and state=='label' and not job['error']:
                times=job['times']; span=times[-1]-times[0] if len(times)>1 else 0
                if span<=0: message='Too few frames - X discard'; continue
                measured=(len(times)-1)/span
                label=LABELS[key]; folder=a.output/label; folder.mkdir(exist_ok=True)
                dest=folder/f'{job["path"].stem}_{label}.mp4'
                # Flag dropped frames, insufficient rate or timing gaps for review.
                max_gap=max(b-a0 for a0,b in zip(times,times[1:]))
                status='ok' if abs(measured-a.fps)<=a.fps*.05 and span>=a.seconds*.9 and job['size']==(a.width,a.height) and job['dropped']==0 and max_gap<=2.5/a.fps else 'review'
                print('Encoding MP4 after capture...',flush=True)
                try: convert(job,dest,measured)
                except Exception as e:
                    dest.unlink(missing_ok=True); print(e,flush=True); message='Conversion failed - retry or X'; continue
                with dest.with_suffix('.timestamps.csv').open('w',newline='') as f:
                    writer=csv.writer(f); writer.writerow(['frame','elapsed_s']); writer.writerows((i,round(t-times[0],6)) for i,t in enumerate(times))
                with manifest.open('a',newline='',encoding='utf-8') as f:
                    writer=csv.writer(f)
                    if f.tell()==0: writer.writerow(FIELDS)
                    writer.writerow([dest.relative_to(a.output).as_posix(),a.subject,a.view,a.session,label,a.fps,round(measured,3),len(times),round(span,3),*job['size'],status])
                job['path'].unlink(missing_ok=True)
                with c.lock: c.job=None
                job=None; counts[label]+=1; state='idle'; message=f'Saved {label}: {measured:.1f} FPS ({status}) - R Record'; print(dest,message,flush=True)
            time.sleep(.002)
    finally:
        if job is not None:
            with c.lock: job['done'].set(); c.job=None
            job['worker'].join()
            print('Unlabeled temporary recording preserved:',job['path'],flush=True)
        c.stop.set(); c.thread.join(timeout=2); cap.release(); cv2.destroyAllWindows()

if __name__=='__main__': main()
