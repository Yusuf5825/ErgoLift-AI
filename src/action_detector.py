import numpy as np
import pandas as pd

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

PROCESSED_DIR = ROOT / "data" / "processed"

POSE_DIR = PROCESSED_DIR / "poses"

MIN_CONF = 0.50

def get_joint_center(keypoints, indices):

    points = keypoints[:, indices, :]

    valid = (
        np.isfinite(points).all(axis=2)
        & (points[:, :, 2] >= MIN_CONF)
    )

    coords = np.where(
        valid[:, :, None],
        points[:, :, :2],
        0.0
    )

    count = valid.sum(axis=1)

    center = np.full(
        (len(keypoints), 2),
        np.nan
    )

    usable = count > 0

    center[usable] = (
        coords.sum(axis=1)[usable]
        / count[usable, None]
    )

    return center
def interpolate_signal(signal, max_gap=5):

    signal = np.asarray(signal, dtype=float)

    output = signal.copy()

    valid = np.flatnonzero(
        np.isfinite(signal)
    )

    for left, right in zip(valid[:-1], valid[1:]):

        gap = right - left - 1

        if 0 < gap <= max_gap:

            output[left:right + 1] = np.linspace(
                signal[left],
                signal[right],
                right - left + 1
            )

    return output
def calculate_motion_signals(keypoints):

    shoulders = get_joint_center(
        keypoints, [5, 6]
    )

    hips = get_joint_center(
        keypoints, [11, 12]
    )

    trunk = shoulders - hips

    trunk_length = np.linalg.norm(
        trunk, axis=1
    )

    valid_lengths = trunk_length[
        np.isfinite(trunk_length)
        & (trunk_length > 1e-6)
    ]

    if len(valid_lengths) == 0:
        raise ValueError("Invalid torso length")

    scale = np.median(valid_lengths)

    hip_height = hips[:, 1] / scale

    shoulder_height = shoulders[:, 1] / scale

    trunk_angle = np.degrees(
        np.arctan2(
            np.abs(trunk[:, 0]),
            -trunk[:, 1]
        )
    )

    return pd.DataFrame({

        "hip_height": hip_height,

        "shoulder_height": shoulder_height,

        "trunk_angle": trunk_angle

    })
def detect_action(keypoints, timestamps):

    signals = calculate_motion_signals(
        keypoints
    )

    timestamps = np.asarray(
        timestamps, dtype=float
    )

    if len(timestamps) < 10:
        raise ValueError("Video is too short")

    fps = 1 / np.median(
        np.diff(timestamps)
    )

    window = max(3, int(fps * 0.20))

    for col in signals.columns:

        signals[col] = interpolate_signal(
            signals[col].values
        )

        signals[col] = (
            signals[col]
            .rolling(
                window,
                center=True,
                min_periods=window
            )
            .median()
        )

    # İlk yarım saniyedeki dik duruş
    baseline_frames = max(
        5, int(fps * 0.5)
    )

    baseline = (
        signals.iloc[:baseline_frames]
        .median()
    )

    if baseline.isna().any():
        raise ValueError("Invalid standing baseline")

    hip_change = np.abs(
        signals["hip_height"]
        - baseline["hip_height"]
    )

    shoulder_change = np.abs(
        signals["shoulder_height"]
        - baseline["shoulder_height"]
    )

    trunk_change = np.abs(
        signals["trunk_angle"]
        - baseline["trunk_angle"]
    ) / 90.0

    motion_score = (
        0.35 * hip_change
        + 0.35 * shoulder_change
        + 0.30 * trunk_change
    )

    score = motion_score.to_numpy()

    if not np.isfinite(score).any():
        raise ValueError("No valid motion signal")

    peak_frame = int(np.nanargmax(score))

    peak_score = score[peak_frame]

    if peak_score < 0.08:
        raise ValueError("Insufficient body movement")

    threshold = max(
        0.05,
        peak_score * 0.15
    )

    active = (
        np.isfinite(score)
        & (score >= threshold)
    )

    start = peak_frame
    end = peak_frame

    while start > 0 and active[start - 1]:
        start -= 1

    while end < len(active) - 1 and active[end + 1]:
        end += 1

    # Hareketin çevresine 0.3 saniye ekle
    padding = int(fps * 0.30)

    start = max(0, start - padding)

    end = min(
        len(keypoints) - 1,
        end + padding
    )

    return {

        "start_frame": start,

        "end_frame": end,

        "peak_frame": peak_frame,

        "start_second": float(timestamps[start]),

        "end_second": float(timestamps[end]),

        "motion_score": score,

        "threshold": threshold,

        "signals": signals

    }
def calculate_coverage(keypoints):

    valid = (
        np.isfinite(
            keypoints[:, :, :2]
        ).all(axis=2)
        & (keypoints[:, :, 2] >= MIN_CONF)
    )

    left_valid = valid[
        :, [5, 11, 13, 15]
    ].all(axis=1)

    right_valid = valid[
        :, [6, 12, 14, 16]
    ].all(axis=1)

    usable = left_valid | right_valid

    return float(usable.mean())