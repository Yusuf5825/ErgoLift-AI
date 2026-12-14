from ergolift.paths import ROOT as PROJECT_ROOT

import cv2
import pandas as pd
from pathlib import Path


# ==============================
# CONFIG
# ==============================

ROOT_DIR = PROJECT_ROOT

CSV_PATH = (
    ROOT_DIR / "data" / "processed" / "lifting_labels.csv"
)

WINDOW_NAME = "ErgoLift - Video Labeling Tool"

LABELS = {
    ord("1"): "squat",
    ord("2"): "semi_squat",
    ord("3"): "stoop",
    ord("u"): "uncertain"
}


# ==============================
# DATA LOADING
# ==============================

def load_data():

    return pd.read_csv(
        CSV_PATH,
        keep_default_na=False
    )


def save_data(df):

    df.to_csv(
        CSV_PATH,
        index=False,
        encoding="utf-8-sig"
    )


# ==============================
# INTERFACE
# ==============================

def draw_interface(frame, row, index, total):

    height, width = frame.shape[:2]

    scale = min(960 / width, 540 / height, 1)

    frame = cv2.resize(
        frame,
        (int(width * scale), int(height * scale))
    )

    lines = [
        f"Video: {index + 1}/{total}",
        f"Name: {row['video']}",
        f"Subject: {row['subject_id']}",
        f"Camera: {row['camera_type']}",
        f"Label: {row['lifting_technique']}",
        "1: Squat | 2: Semi-squat | 3: Stoop",
        "SPACE: Pause | R: Replay | U: Uncertain",
        "N: Next | B: Back | Q: Save and Quit"
    ]

    frame = cv2.copyMakeBorder(
        frame,
        0, 205, 0, 0,
        cv2.BORDER_CONSTANT,
        value=(25, 25, 25)
    )

    start_y = frame.shape[0] - 180

    for i, text in enumerate(lines):

        cv2.putText(
            frame,
            text,
            (10, start_y + i * 23),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 255, 255),
            1,
            cv2.LINE_AA
        )

    return frame


# ==============================
# VIDEO PLAYER
# ==============================

def play_video(row, index, total):

    cap = cv2.VideoCapture(row["video_path"])

    if not cap.isOpened():

        print("Video acilamadi:", row["video"])

        cap.release()
        return "next"

    fps = cap.get(cv2.CAP_PROP_FPS)

    delay = max(1, int(1000 / fps)) if fps > 0 else 33

    paused = False
    frame = None

    while True:

        if not paused or frame is None:

            ret, new_frame = cap.read()

            if not ret:

                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

                ret, new_frame = cap.read()

                if not ret:
                    cap.release()
                    return "next"

            frame = new_frame

        display_frame = draw_interface(
            frame.copy(),
            row,
            index,
            total
        )

        cv2.imshow(WINDOW_NAME, display_frame)

        key = cv2.waitKey(
            30 if paused else delay
        ) & 0xFF

        if key in LABELS:

            cap.release()
            return LABELS[key]

        elif key == ord(" "):

            paused = not paused

        elif key == ord("r"):

            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            frame = None
            paused = False

        elif key == ord("n"):

            cap.release()
            return "next"

        elif key == ord("b"):

            cap.release()
            return "back"

        elif key == ord("q") or key == 27:

            cap.release()
            return "quit"

        if cv2.getWindowProperty(
            WINDOW_NAME, cv2.WND_PROP_VISIBLE
        ) < 1:

            cap.release()
            return "quit"


# ==============================
# MAIN
# ==============================

def main():

    df = load_data()

    total = len(df)

    unlabeled = df.index[
        df["lifting_technique"] == "unlabeled"
    ].tolist()

    if not unlabeled:

        print("Tum videolar etiketlenmis.")
        print(df["lifting_technique"].value_counts())
        return

    index = unlabeled[0]

    cv2.namedWindow(
        WINDOW_NAME,
        cv2.WINDOW_NORMAL
    )

    try:

        while 0 <= index < total:

            row = df.iloc[index]

            result = play_video(
                row,
                index,
                total
            )

            if result == "quit":

                break

            elif result == "next":

                index += 1

            elif result == "back":

                index = max(0, index - 1)

            else:

                df.loc[
                    df.index[index],
                    "lifting_technique"
                ] = result

                save_data(df)

                print(
                    f"[{index + 1}/{total}] "
                    f"{row['video']} -> {result}"
                )

                index += 1

    finally:

        save_data(df)
        cv2.destroyAllWindows()

        print("\nLabel Distribution:")
        print(df["lifting_technique"].value_counts())


if __name__ == "__main__":

    main()
