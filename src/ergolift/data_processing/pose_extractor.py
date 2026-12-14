"""Extract full-video COCO-17 pose sequences from unified_dataset.csv."""
import argparse
from pathlib import Path
import hashlib
import json
import os
import numpy as np
import pandas as pd
import cv2

from ergolift.paths import ROOT


def resolve_path(value):
    path = Path(str(value))
    return path if path.is_absolute() else ROOT / path


def extract_keypoints(result, min_conf=0.5):

    empty = np.full((17, 3), np.nan, dtype=np.float32)
    empty[:, 2] = 0

    n = 0 if result.keypoints is None else len(result.keypoints)

    # Hiç insan bulunamadıysa
    if n == 0:
        return empty, n

    # Tek insan bulunduysa
    if n == 1:
        selected_idx = 0

    # Birden fazla insan bulunduysa
    else:

        boxes = result.boxes.xyxy.cpu().numpy()

        confidences = result.boxes.conf.cpu().numpy()

        # Bounding box genişlik ve yükseklik
        widths = boxes[:, 2] - boxes[:, 0]
        heights = boxes[:, 3] - boxes[:, 1]

        # Bounding box alanları
        areas = widths * heights

        # Alan ve confidence tabanlı kişi seçim skoru
        scores = areas * confidences

        # En yüksek skora sahip kişiyi seç
        selected_idx = int(np.argmax(scores))

    # Seçilen kişinin keypointleri
    data = (
        result.keypoints.data[selected_idx]
        .cpu()
        .numpy()
        .astype(np.float32)
    )

    if data.shape != (17, 3):
        raise ValueError(
            f"Unexpected keypoint shape: {data.shape}"
        )

    # Güvenilir keypoint kontrolü
    valid = (
        np.isfinite(data).all(axis=1)
        & (data[:, 2] >= min_conf)
    )

    data[~valid, :2] = np.nan

    data[~np.isfinite(data[:, 2]), 2] = 0

    return data, n


def get_timestamps(path, n, fps, source):
    sidecar = path.with_suffix('.timestamps.csv')
    if source == 'custom' and sidecar.is_file():
        try:
            df = pd.read_csv(sidecar)
            t = df['elapsed_s'].to_numpy(dtype=float)
            if (len(t) == n and np.array_equal(df['frame'].to_numpy(), np.arange(n))
                    and np.isfinite(t).all() and np.all(np.diff(t) > 0)):
                return t - t[0], 'capture_sidecar'
        except (ValueError, KeyError, OSError):
            pass
    return np.arange(n, dtype=float) / fps, ('fps_fallback' if source == 'custom' else 'video_fps')


def extract_video(path, model, args, source):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise RuntimeError('Cannot open video')
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError('Invalid video FPS')
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        expected = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        poses, people, batch = [], [], []
        def infer(frames):
            kwargs = dict(imgsz=args.imgsz, conf=args.det_conf, verbose=False)
            if args.device is not None:
                kwargs['device'] = args.device
            results = model.predict(frames, **kwargs)
            if len(results) != len(frames):
                raise RuntimeError('Unexpected result count')
            for result in results:
                points, n = extract_keypoints(result, args.kpt_conf)
                poses.append(points)
                people.append(n)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            batch.append(frame)
            if len(batch) >= args.batch:
                infer(batch)
                batch.clear()
        if batch:
            infer(batch)
        if not poses:
            raise RuntimeError('No decoded frames')
        points = np.stack(poses)
        times, timing_source = get_timestamps(path, len(points), fps, source)
        return dict(keypoints=points, timestamps=times, person_count=np.asarray(people, dtype=np.int32),
                    fps=fps, width=width, height=height, expected_frames=expected,
                    timing_source=timing_source)
    finally:
        cap.release()


def quality(data):
    valid = np.isfinite(data['keypoints'][:, :, :2]).all(axis=2)
    # At least one complete shoulder-hip-knee-ankle chain in each usable frame.
    usable = valid[:, [5,11,13,15]].all(axis=1) | valid[:, [6,12,14,16]].all(axis=1)
    n = len(valid)
    return dict(frames=n, usable_frames=int(usable.sum()), coverage=float(usable.mean()),
                single_person_ratio=float((data['person_count'] == 1).mean()),
                keypoint_coverage=float(valid.mean()), fps=float(data['fps']),
                timing_source=str(data['timing_source']),
                expected_frames=int(data['expected_frames']),
                status='ok' if usable.mean() >= .8 and (int(data['expected_frames']) <= 0 or n == int(data['expected_frames'])) and str(data['timing_source']) != 'fps_fallback' else 'review')


def signature(path, row, args):
    stat = path.stat()
    sidecar = path.with_suffix('.timestamps.csv')
    weights = Path(args.weights)
    metadata = [str(path.resolve()), stat.st_size, stat.st_mtime_ns,
                sidecar.stat().st_mtime_ns if sidecar.exists() else None,
                str(weights), weights.stat().st_mtime_ns if weights.exists() else None,
                args.imgsz, args.det_conf, args.kpt_conf, str(row['source'])]
    return hashlib.sha256(json.dumps(metadata).encode()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input', type=Path, default=ROOT/'data/processed/unified_dataset.csv')
    p.add_argument('--output', type=Path, default=ROOT/'data/processed/poses')
    p.add_argument('--weights', default='yolo26n-pose.pt')
    p.add_argument('--device', default=None, help='0 for CUDA, cpu for CPU; default auto')
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--batch', type=int, default=8)
    p.add_argument('--det-conf', type=float, default=.25)
    p.add_argument('--kpt-conf', type=float, default=.5)
    p.add_argument('--limit', type=int, default=None)
    p.add_argument('--overwrite', action='store_true')
    args = p.parse_args()
    if args.batch < 1 or not 0 <= args.kpt_conf <= 1 or not 0 <= args.det_conf <= 1:
        p.error('Invalid batch or confidence')
    df = pd.read_csv(args.input)
    required = {'video_id','video_path','subject_id','label','label_id','source'}
    if not required.issubset(df.columns):
        raise ValueError(f'Missing columns: {required-set(df.columns)}')
    if not df.video_id.is_unique or not df.video_id.astype(str).str.fullmatch(r'[A-Za-z0-9_-]+').all():
        raise ValueError('Invalid or duplicate video_id')
    if args.limit is not None:
        df = df.head(args.limit)
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output.parent / 'pose_extraction_report.csv'
    if args.limit is not None:
        report_path = args.output.parent / 'pose_extraction_pilot_report.csv'
    from ultralytics import YOLO
    weight_path = ROOT / args.weights
    if weight_path.is_file():
        args.weights = str(weight_path)
    print(f'Loading {args.weights} | videos: {len(df)}', flush=True)
    model = YOLO(args.weights)
    rows = []
    for i, (_, row) in enumerate(df.iterrows(), 1):
        dest = args.output / f"{row['video_id']}.npz"
        info = row.to_dict()
        info['pose_path'] = str(dest)
        try:
            path = resolve_path(row.video_path)
            sig = signature(path, row, args)
            cached = False
            if dest.exists() and not args.overwrite:
                try:
                    with np.load(dest, allow_pickle=False) as old:
                        if str(old['signature']) == sig:
                            data = {k: old[k] for k in old.files}
                            info.update(quality(data))
                            cached = True
                except (OSError, ValueError, KeyError):
                    pass
            if not cached:
                data = extract_video(path, model, args, row.source)
                info.update(quality(data))
                tmp = dest.with_suffix('.tmp.npz')
                np.savez_compressed(tmp, **data, signature=sig)
                os.replace(tmp, dest)
            info['cached'] = cached
            info['error'] = ''
            print(f"[{i}/{len(df)}] {row.video_id}: {info['frames']} frames | coverage {info['coverage']:.1%} | {info['status']}" + (' (cached)' if cached else ''), flush=True)
        except Exception as exc:
            info.update(status='error', error=str(exc), pose_path='')
            print(f'[{i}/{len(df)}] {row.video_id}: ERROR {exc}', flush=True)
        rows.append(info)
        tmp_report = report_path.with_suffix('.tmp.csv')
        pd.DataFrame(rows).to_csv(tmp_report, index=False, encoding='utf-8-sig')
        os.replace(tmp_report, report_path)
    if rows:
        print(pd.DataFrame(rows)['status'].value_counts().to_string())
    print(f'Report: {report_path}')


if __name__ == '__main__':
    main()
