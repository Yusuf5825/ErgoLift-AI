# ErgoLift AI — Adaptive Detection patch
Extract into <PROJECT_ROOT>, replacing only the named files. Requires previous V4, V6, V6.1 and Final Demo packages. Includes the prior FFmpeg fix. No training/checkpoint changes.

```powershell
python -u src/test_adaptive_detection.py
python -m streamlit run src/demo_app_final.py
```
Default pose model m, ROI enabled. For controlled comparisons use n + ROI first (object changes alone), then m + ROI (pose changes). Toggle ROI off for the baseline. First run may download pose weights. No need for new video. A question mark means a heuristic ambiguity warning (max softmax <.65 or margin <.20), not a new prediction or calibrated confidence. No automatic selective pose retry: choosing m reruns the full pose pass, preserving identity/segmentation consistency.

To test all three development videos using cached V4 pose without rerunning YOLO Pose:
```powershell
python -u src/batch_adaptive_audit.py --audit "results/demo_v4_audit/20261213_205847" --device cuda
```
Output: results/demo_adaptive_audit/<run>/verification_candidates.csv and video_summary.csv. This tests ROI and association changes only. The demo can test m independently. The full-frame detection remains enabled in adaptive mode; body and wrist crops add real observations in original coordinates. Background boxes are hidden by default except near wrists or selected evidence, and can be enabled for diagnostics. Optical flow is used for association only; missing detections are not invented, and no inferred boxes are displayed. Long occlusions can still fail. No claim of improvement until actual GPU/video test.
