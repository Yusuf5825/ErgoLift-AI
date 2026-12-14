# ErgoLift AI — Demo V1

Extract the ZIP into the existing project root. All files are additions; existing training, Dataset V1/V2 and results are unchanged. Uses existing src/action_detector.py, feature_extractor_v2.py, preprocessing.py, normalization.py, models/gru_attention.py. Requires the frozen Angles Only seed 7 checkpoint and Dataset V2 scaler in their original paths. Checkpoint SHA-256 is checked against final_test/primary_model.json's recorded hash.

## Windows / VS Code terminal (active project venv)

```powershell
python -m pip install streamlit matplotlib
python -u src/test_action_detector_v2.py
python -u src/audit_action_v2.py --split train
python -m streamlit run src/demo_app.py
```

CLI without UI:

```powershell
python -u src/inference_pipeline.py "C:\path\video.mp4" --device cuda
```

Select CPU if CUDA is unavailable. The first YOLO load may require downloading the weights if not present. Upload a short MP4 (browser-compatible H.264 recommended for playback). AVI may decode for inference but not play in the browser. No new timestamps are manually supplied.

## Scope

Single person, stationary camera, side/oblique view, standing at start and between cycles, visible body, one lifting action per continuous bend-and-return cycle. Multiple completed cycles are supported. If multiple people are detected in any frame, or a clear tracking discontinuity occurs, the demo refuses the video instead of mixing identities. This is deliberately conservative; missed detections can still occur. Incomplete cycles, long pose gaps and inadequate angular coverage are not classified. Pose alone cannot establish that an object was lifted, distinguish all placement actions, or certify safe lifting. Closely spaced cycles without upright recovery can merge; secondary bending after recovery can be a separate candidate. FPS-derived times assume constant frame rate. Skeleton preview is a selectable frame, not synchronized overlay playback. Analysis is offline after upload, not live webcam inference.

## Validation

The synthetic detector tests cover 1/2/3 cycles, stillness and truncated cycle. The audit compares the automatic interval with manual V2 annotations on train videos (best-overlap interval IoU, signed boundary errors, count and missed detections). It does not change any dataset or model. Tune only on development data, keep already reported test results frozen; use newly recorded videos for independent end-to-end evaluation, including negatives and consecutive lifts. Existing classifier test accuracy is conditional on manual segmentation, not an end-to-end accuracy guarantee. Audit uses cached pose arrays, while demo uses fresh YOLO inference; these may differ.
