# ErgoLift AI — Object verification V5 (experimental)
Extract into project root. Existing V4 audit and raw video files required. No retraining, no annotation read, no overwrite. Use the original MP4 files matching cached V4 pose frame counts and FPS.

```powershell
python -u src/test_action_verifier.py
python -u src/batch_demo_audit_v5.py --audit "results/demo_v4_audit/YOUR_RUN_FOLDER" --device cuda
python -m streamlit run src/demo_app_v4.py
```
First run can download YOLO-World weights and its text encoder dependencies. Keep existing Ultralytics/PyTorch environment; if dependency errors occur, inspect the error rather than upgrading CUDA blindly. Default prompts: cardboard box, plastic crate, package, storage container, bag, suitcase, basket, bucket. Object detector runs at approximately 5 FPS only in V4 candidate windows. `--sample-fps 10` is available for fast motion. The audit uses V4 reports; it does not recover lifts missed by V3 or change classifier predictions. The UI reviews cached outputs, it is not a new live pipeline.

Results: `results/demo_v5_audit/<run>/verification_candidates.csv`, `video_summary.csv`, per-video `report.json`, `object_tracks.json`. The last file contains frame/box/confidence evidence. `lift_supported` = near-wrist object rising in image plane; `lowering_supported` = descending; `uncertain` = missing/conflicting evidence. No detection is not proof of no load. Default heuristics: 0.35 torso lengths wrist-to-box distance, 0.40 torso lengths net vertical displacement, minimum 0.4 s observed contact span, maximum 0.65 s gap. These are uncalibrated, not physical proof. Static camera assumed. Association can fail when boxes overlap, get occluded, or exchange identities. Front-view classification remains limited. Multi-person shared object ambiguity is flagged. Evaluate with separate manual labels and include missed candidates.
