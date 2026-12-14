"""Offline, browser-synchronised playback; no model calls during seeking."""
import base64, json, shutil, subprocess
from pathlib import Path
import numpy as np


def encode_browser_video(source, target, fps):
    from fractions import Fraction
    import tempfile
    import cv2
    source, target = Path(source).resolve(), Path(target).resolve()
    if not source.is_file():
        raise FileNotFoundError(str(source))
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError('Invalid FPS')
    rate = str(Fraction(float(fps)).limit_denominator(100000))
    exes = []
    try:
        import imageio_ffmpeg
        exes.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:
        pass
    system = shutil.which('ffmpeg')
    if system and system not in exes: exes.append(system)
    if not exes:
        raise RuntimeError('FFmpeg bulunamadı: python -m pip install imageio-ffmpeg')
    errors = []
    def inspect():
        cap = cv2.VideoCapture(str(target))
        try:
            if not cap.isOpened(): raise RuntimeError('Çıktı video okunamadı')
            return int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
        finally: cap.release()
    def diagnostic(p):
        return f'FFmpeg çıkış kodu: {p.returncode} (0x{p.returncode & 0xffffffff:08X})\n' + (p.stderr or p.stdout or 'FFmpeg hata metni üretmedi.').strip()[-3000:]
    cap = cv2.VideoCapture(str(source))
    expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)); cap.release()
    for exe in exes:
        try:
            target.unlink(missing_ok=True)
            cmd = [exe,'-hide_banner','-loglevel','warning','-y','-threads','2','-i',str(source),'-map','0:v:0','-an','-vf',f'setpts=N/({fps:.9f}*TB),scale=-2:trunc(min(720\\,ih)/2)*2','-r',rate,'-c:v','libx264','-threads','2','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
            p = subprocess.run(cmd,capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=600)
            if p.returncode: raise RuntimeError(diagnostic(p))
            count, actual = inspect()
            if (expected > 0 and count != expected) or abs(actual-fps) > .05:
                raise RuntimeError(f'Kare/FPS uyuşmazlığı: {count}/{expected}, {actual}/{fps}')
            return count, actual
        except Exception as exc:
            errors.append(f'Doğrudan dönüşüm ({exe}): {exc!s}')
        # Fallback: OpenCV decodes source; FFmpeg only encodes raw frames.
        cap = cv2.VideoCapture(str(source)); proc = None
        try:
            ok, frame = cap.read()
            if not ok: raise RuntimeError('OpenCV kaynak videoyu okuyamadı')
            h,w = frame.shape[:2]; scale = min(1,720/h)
            w2,h2 = max(2,int(w*scale)//2*2), max(2,int(h*scale)//2*2)
            target.unlink(missing_ok=True)
            cmd = [exe,'-hide_banner','-loglevel','warning','-y','-f','rawvideo','-pix_fmt','bgr24','-s',f'{w2}x{h2}','-r',rate,'-i','pipe:0','-an','-c:v','libx264','-threads','2','-preset','fast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(target)]
            with tempfile.TemporaryFile() as log:
                proc = subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=subprocess.DEVNULL,stderr=log)
                count = 0
                try:
                    while ok:
                        proc.stdin.write(cv2.resize(frame,(w2,h2),interpolation=cv2.INTER_AREA).tobytes())
                        count += 1
                        ok,frame = cap.read()
                    proc.stdin.close()
                    proc.wait(timeout=120)
                except Exception:
                    if proc.poll() is None: proc.kill()
                    proc.wait(); raise
                finally:
                    log.seek(0); details = log.read().decode('utf-8','replace')[-3000:]
                if proc.returncode: raise RuntimeError(f'FFmpeg çıkış kodu: {proc.returncode}; {details}')
            actual_count, actual_rate = inspect()
            if actual_count != count or abs(actual_rate-fps) > .05:
                raise RuntimeError(f'Kare/FPS uyuşmazlığı: {actual_count}/{count}, {actual_rate}/{fps}')
            return actual_count, actual_rate
        except Exception as exc:
            errors.append(f'OpenCV yedek dönüşüm ({exe}): {exc!s}')
        finally:
            cap.release()
            if proc is not None and proc.poll() is None: proc.kill(); proc.wait()
    raise RuntimeError('Video dönüştürme başarısız.\n'+'\n'.join(errors))


def clean(v):
    if isinstance(v,np.ndarray): return clean(v.tolist())
    if isinstance(v,(np.integer,)): return int(v)
    if isinstance(v,(float,np.floating)): return float(v) if np.isfinite(v) else None
    if isinstance(v,dict): return {str(k):clean(x) for k,x in v.items()}
    if isinstance(v,(list,tuple)): return [clean(x) for x in v]
    return v


def player_html(video_bytes, full, source_width, source_height):
    people=[]
    for tid,p in full['people'].items():
        ev=[]
        for e in p['events']:
            ev.append({k:e.get(k) for k in ('start_sec','end_sec','start_frame','end_frame','prediction','probabilities','angles','relative_seconds','object_verification','technique_ambiguous')})
        people.append(dict(id=tid,points=np.round(p['keypoints'],3),score=np.round(p['score'],4),events=ev))
    payload=clean(dict(fps=full['fps'],frames=full['frames'],width=source_width,height=source_height,people=people,objects=full['object_tracks']))
    template=Path(__file__).with_name('sync_player.html').read_text(encoding='utf-8')
    return template.replace('__PAYLOAD__',json.dumps(payload,ensure_ascii=True,separators=(',',':'),allow_nan=False).replace('</','<\\/')).replace('__VIDEO__',base64.b64encode(video_bytes).decode('ascii'))
