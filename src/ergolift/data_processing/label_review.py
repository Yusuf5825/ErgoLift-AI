"""ErgoLift human-in-the-loop review. Run from project root on a desktop."""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import math
import cv2
import numpy as np
import pandas as pd
from ergolift.data_processing.auto_labeler_v2 import classify, SIDES
from ergolift.data_processing.feature_extractor import knee_flexion, trunk_inclination

from ergolift.paths import ROOT
WINDOW = 'ErgoLift - Final Label Review'
LABELS = {ord('1'): 'squat', ord('2'): 'semi_squat', ord('3'): 'stoop', ord('u'): 'uncertain'}
VALID = set(LABELS.values())


def number(value):
    try:
        value = float(value)
        return value if math.isfinite(value) else None
    except (ValueError, TypeError):
        return None


def fmt(value, suffix=''):
    v = number(value)
    return f'{v:.1f}{suffix}' if v is not None else 'N/A'


def save(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    df.to_csv(tmp, index=False, encoding='utf-8-sig')
    tmp.replace(path)


def load_data(source, output):
    df = pd.read_csv(source, keep_default_na=False, dtype=str)
    required = {'video','video_path','lifting_technique','auto_label','auto_status','camera_type'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing CSV columns: {required-set(df.columns)}')
    if df.video.duplicated().any():
        raise ValueError('Duplicate video names; resolve before review.')
    for col in ('final_label','reviewed_at','review_decision'):
        df[col] = ''
    if output.exists():
        old = pd.read_csv(output, keep_default_na=False, dtype=str)
        if old.video.duplicated().any() or set(old.video)!=set(df.video):
            raise ValueError('Existing review CSV has different videos. Use a new output file.')
        old = old.set_index('video')
        for col in ('lifting_technique','auto_label','auto_status'):
            if not df[col].equals(df.video.map(old[col])):
                raise ValueError('Source labels changed. Use a new output file to preserve earlier review.')
        for col in ('final_label','reviewed_at','review_decision'):
            df[col] = df.video.map(old[col]).fillna('')
    return df


def pose_info(model, frame, conf, imgsz, preferred):
    r = model.predict(frame, conf=0.5, imgsz=imgsz, verbose=False)[0]
    if r.keypoints is None or len(r.keypoints)!=1:
        return None, 'No unique person detected'
    pts = r.keypoints.data[0].cpu().numpy()
    if pts.shape != (17,3):
        return None, 'Unexpected keypoint shape'
    candidates = []
    for side, ids in SIDES.items():
        p = pts[ids]
        if not np.isfinite(p).all() or p[:,2].min()<conf or np.any(np.all(p[:,:2]==0,axis=1)):
            continue
        s,h,k,a = p[:,:2]
        knee = knee_flexion(h,k,a)
        trunk = trunk_inclination(s,h)
        if np.isfinite([knee,trunk]).all():
            candidates.append((side,float(knee),float(trunk),float(p[:,2].min()),p[:,:2]))
    if not candidates:
        return None, 'Low keypoint confidence'
    best = max(candidates,key=lambda c:(c[0]==preferred,c[3]))
    return best, 'OK'


def draw(frame, row, info, message, index, total, reviewed, sec, duration, paused, show_pose, conf, notice):
    h,w = frame.shape[:2]
    scale = min(850/w, 600/h)
    image = cv2.resize(frame,(max(1,round(w*scale)),max(1,round(h*scale))))
    canvas = np.full((740,1280,3), (25,28,34), dtype=np.uint8)
    ih,iw=image.shape[:2]; x0=(860-iw)//2; y0=42+(600-ih)//2
    canvas[y0:y0+ih,x0:x0+iw]=image
    def txt(text,x,y,color=(230,235,240),size=.55):
        cv2.putText(canvas,str(text),(x,y),cv2.FONT_HERSHEY_SIMPLEX,size,color,1,cv2.LINE_AA)
    if show_pose and info is not None:
        side,k,t,q,pts=info
        coords=np.round(pts*scale+[x0,y0]).astype(int)
        for a,b in zip(coords[:-1],coords[1:]):
            cv2.line(canvas,tuple(a),tuple(b),(70,230,120),3,cv2.LINE_AA)
        for p in coords: cv2.circle(canvas,tuple(p),5,(0,220,255),-1,cv2.LINE_AA)
        hip=coords[1]; knee=coords[2]
        cv2.line(canvas,tuple(hip),(int(hip[0]),max(y0,int(hip[1])-80)),(0,190,255),2)
        txt(f'T {t:.1f}',int(hip[0])+8,int(hip[1])-8,(0,220,255))
        txt(f'K {k:.1f}',int(knee[0])+8,int(knee[1])+16,(0,220,255))
    txt(f'ErgoLift | Video {index+1}/{total} | Reviewed {reviewed}/{total}',15,28,size=.7)
    txt(str(row.video)[:105],15,665)
    txt(f'{sec:.2f} / {duration:.2f} s | {"PAUSED" if paused else "PLAYING"} | {row.camera_type}',15,690)
    cv2.rectangle(canvas,(15,704),(845,712),(70,75,83),-1)
    if duration>0: cv2.rectangle(canvas,(15,704),(15+int(830*min(1,sec/duration)),712),(90,190,245),-1)
    x=875; y=32
    def line(s,color=(230,235,240),size=.53,step=25):
        nonlocal y
        txt(s,x,y,color,size); y+=step
    green=(100,230,150); amber=(90,210,255); muted=(170,180,195)
    line('STORED VIDEO SUMMARY (V2)',muted,.59,30)
    line(f'Manual: {row.lifting_technique}')
    line(f'Auto: {row.auto_label}  ({row.auto_status})',amber)
    line(f'Knee: {fmt(row.get("knee_flexion_deg")," deg")}')
    line(f'Trunk: {fmt(row.get("trunk_inclination_deg")," deg")}')
    line(f'Peak time: {fmt(row.get("peak_second")," s")}')
    line(f'Coverage: {fmt((number(row.get("coverage")) or 0)*100,"%") if number(row.get("coverage")) is not None else "N/A"}')
    line(f'Agreement: {fmt((number(row.get("agreement")) or 0)*100,"%") if number(row.get("agreement")) is not None else "N/A"}')
    line(f'Final: {row.final_label or "NOT REVIEWED"}',green,.62,37)
    line('CURRENT FRAME (2D ESTIMATE)',muted,.59,30)
    if info is not None:
        side,k,t,q,_=info
        line(f'Knee flexion: {k:.1f} deg | {side}')
        line(f'Trunk tilt: {t:.1f} deg')
        line(f'Keypoint min confidence: {q:.2f}')
        line(f'Frame rule: {classify(k,t)}',amber)
    else:
        line(message,amber); line('Knee / trunk: N/A'); line('Frame rule: unavailable'); line('Manual decision remains enabled')
    line(f'Keypoint threshold: {conf:.2f}',muted,step=32)
    line('1 Squat  |  2 Semi-squat  |  3 Stoop',green)
    line('U Uncertain  |  M Keep manual')
    line('A Accept V2 (only if status OK)')
    line('Space Pause  |  R Replay  |  P Pose toggle')
    line('J/L -/+ 0.25s  |  K Go to V2 peak')
    line('N Skip  |  B Back  |  Q Save & quit')
    if notice: txt(notice[:95],15,733,amber,.48)
    return canvas


def review_video(model,row,index,total,reviewed,args):
    path=Path(row.video_path)
    if not path.is_absolute(): path=ROOT/path
    cap=cv2.VideoCapture(str(path))
    fps=cap.get(cv2.CAP_PROP_FPS); count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    readable=cap.isOpened() and fps>0 and count>0
    if not readable: print(f'Cannot open: {path}',flush=True)
    duration=count/fps if readable else 0
    stride=max(1,round(fps/args.review_fps)) if readable else 1
    idx=0; paused=False; show_pose=True; cache={}; notice=''; need_read=True
    frame=np.zeros((480,640,3),np.uint8); info=None; message='Video unavailable'
    try:
        while True:
            if need_read:
                if readable:
                    cap.set(cv2.CAP_PROP_POS_FRAMES,idx)
                    ret, f=cap.read()
                    if ret:
                        frame=f
                        if idx not in cache:
                            try: cache[idx]=pose_info(model,frame,args.conf,args.imgsz,row.get('selected_side',''))
                            except Exception as e:
                                cache[idx]=(None,'Pose inference failed'); print(f'Pose error {row.video}: {e}',flush=True)
                        info,message=cache[idx]
                    else:
                        frame=np.zeros((480,640,3),np.uint8); info=None; message='Frame unreadable'; paused=True
                else: paused=True
                need_read=False
            screen=draw(frame,row,info,message,index,total,reviewed,idx/fps if readable else 0,duration,paused,show_pose,args.conf,notice)
            cv2.imshow(WINDOW,screen)
            key=cv2.waitKey(40 if paused else max(1,round(1000*stride/fps))) & 0xff if readable else cv2.waitKey(50)&0xff
            if key in LABELS: return LABELS[key],'human_selected'
            if key==ord('m') and row.lifting_technique in VALID: return row.lifting_technique,'human_kept_manual'
            if key==ord('a'):
                if row.auto_status=='ok' and row.auto_label in VALID-{'uncertain'}: return row.auto_label,'human_accepted_v2'
                notice='V2 not OK. Choose 1/2/3/U manually.'
            if key in (ord('q'),27): return None,'quit'
            if key==ord('n'): return None,'next'
            if key==ord('b'): return None,'back'
            if key==ord(' '): paused=not paused
            if key==ord('p'): show_pose=not show_pose
            if readable and key in (ord('r'),ord('j'),ord('l'),ord('k')):
                if key==ord('r'): idx=0; paused=False
                elif key==ord('k'):
                    peak=number(row.get('peak_second'))
                    if peak is None: notice='No stored V2 peak time.'
                    else: idx=min(count-1,max(0,round(peak*fps))); paused=True
                else: idx=min(count-1,max(0,idx+round(fps*.25)*(1 if key==ord('l') else -1))); paused=True
                need_read=True
            elif readable and not paused:
                idx=(idx+stride) if idx+stride<count else 0; need_read=True
            if cv2.getWindowProperty(WINDOW,cv2.WND_PROP_VISIBLE)<1: return None,'quit'
    finally: cap.release()


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,default=ROOT/'data/processed/lifting_auto_labels_v2.csv')
    p.add_argument('--output',type=Path,default=ROOT/'data/processed/lifting_final_labels.csv')
    p.add_argument('--weights',default='yolo26n-pose.pt')
    p.add_argument('--conf',type=float,default=.5)
    p.add_argument('--imgsz',type=int,default=640)
    p.add_argument('--review-fps',type=float,default=10)
    p.add_argument('--from-start',action='store_true',help='Review earlier decisions again')
    args=p.parse_args()
    if args.input.resolve()==args.output.resolve(): p.error('Input and output must differ')
    if not 0<args.conf<=1 or args.review_fps<=0 or args.imgsz<=0: p.error('Invalid parameters')
    df=load_data(args.input,args.output)
    pending=df.index[df.final_label.eq('')].tolist()
    if not pending and not args.from_start: print('All reviewed. Use --from-start to edit.'); return
    save(df,args.output)
    from ultralytics import YOLO
    print(f'Loading pose model; {len(df)} videos; {len(pending)} pending',flush=True)
    model=YOLO(args.weights)
    index=0 if args.from_start else pending[0]
    cv2.namedWindow(WINDOW,cv2.WINDOW_NORMAL); cv2.resizeWindow(WINDOW,1280,740)
    try:
        while 0<=index<len(df):
            row=df.iloc[index]
            label,decision=review_video(model,row,index,len(df),int(df.final_label.ne('').sum()),args)
            if decision=='quit': break
            if decision=='back': index=max(0,index-1); continue
            if label is not None:
                df.loc[index,['final_label','reviewed_at','review_decision']]=[label,datetime.now(timezone.utc).isoformat(),decision]
                save(df,args.output)
                print(f'[{index+1}/{len(df)}] {row.video}: {label} ({decision})',flush=True)
            index+=1
    finally:
        save(df,args.output); cv2.destroyAllWindows()
        print(df.final_label.replace('','pending').value_counts()); print('Saved:',args.output)


if __name__=='__main__': main()
