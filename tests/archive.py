"""Use an authorized local archive without writing back or running a detector."""
import _paths
from ergolift.paths import ROOT
from analysis_library import Library, digest, identity
from sync_player import player_html, encode_browser_video
from pathlib import Path
import tempfile
import cv2

lib = Library(ROOT / "results/video_library")
key, _ = lib.entries()[0]
full, meta, source = lib.load(key)
assert digest(source) == meta["sha256"]
assert identity(meta["sha256"], meta["settings"], ROOT) == key
changed = dict(meta["settings"], adaptive=not meta["settings"]["adaptive"])
assert identity(meta["sha256"], changed, ROOT) != key
video = source.with_name("playback.mp4")
cap = cv2.VideoCapture(str(video))
assert cap.isOpened()
frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
fps = cap.get(cv2.CAP_PROP_FPS)
print("source", full["frames"], full["fps"], "playback", frames, fps)
assert abs(frames/fps - full["frames"]/full["fps"]) <= 2/fps
for frame in [0, frames//2, frames-1]:
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame)
    ok, image = cap.read()
    assert ok
cap.release()
html = player_html(video.read_bytes(), full, full["source_width"], full["source_height"])
assert "__PAYLOAD__" not in html and "__VIDEO__" not in html and "requestVideoFrameCallback" in html
with tempfile.TemporaryDirectory() as folder:
    dest = Path(folder)/"test.mp4"
    encode_browser_video(video, dest, fps)
    assert dest.stat().st_size
print("archive, conversion and template OK")
