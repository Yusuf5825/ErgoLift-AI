# Action Detector V3
Extract into project root. Existing V2, dataset and classifiers stay unchanged.

1. `python -u src/test_action_detector_v3.py`
2. `python -u src/audit_action_v3.py --split train --plots`
3. `python -u src/optimize_action_detector.py --trials 40`
4. Run notebooks/14_action_detection_analysis.ipynb.

Optional after reviewing the calibration holdout: `python -u src/audit_action_v3.py --split train --config results/demo_action_audit_v3/calibration/best_config.json --output results/demo_action_audit_v3/optimized --plots`.

The demo still uses V2 intentionally until V3 is reviewed. To integrate later, change the import in inference_pipeline.py and explicitly pass Settings loaded from the frozen configuration. V3 uses one early baseline, torso core cycles, and bounded post-lift wrist movement. A new core is a hard boundary. It cannot reliably distinguish a second deep placement bend from another lift, detect objects, or recover missing motion. No automatic multi-person support. Audit uses stored pose arrays, not end-to-end video extraction. Holdout from training subjects only; custom training subject stays in calibration when possible. No test data used. Existing audit results are separate; re-running audit in same folder replaces that audit CSV.
