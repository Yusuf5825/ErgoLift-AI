# ErgoLift AI — Dataset V2 (reviewed, provisional)

Extract into project root. Only new file `src/apply_review_decisions.py` is installed. Keep existing `feature_extractor_v2.py`, `preprocessing.py`, `normalization.py` and V1 data.

Inputs: `results/data_quality/audit.csv`, `results/data_quality/review_decisions.csv`, `data/splits/split_manifest.csv`, cached original and selected retry poses.

```powershell
python -u src/apply_review_decisions.py --plan-only
python -u src/apply_review_decisions.py
```

V2 is written exclusively to `data/dataset_v2`. Existing destination is refused; if a run fails, use a new `--name dataset_v2_retry` (or inspect and remove only the incomplete V2 folder yourself).

All manually entered time intervals are used, including rows marked uncertain, provisionally. The GUI recorded frame/FPS times, so the script converts back to frame indices and retains actual pose timestamps for feature calculations. Original labels are retained unless an explicit valid label proposal accompanies a non-uncertain/non-exclusion decision. An uncertain label proposal is not a fourth class. No raw video is deleted. Pending rows, pose-related notes and low coverage are flagged in quality_comparison.csv. A failed extraction is reported, not silently filled. V1 subject assignments remain fixed, even for a recovered video. Scaling is fitted only on V2 training data.

For a separate time-only sensitivity dataset:
```powershell
python -u src/apply_review_decisions.py --name dataset_v2_time_only --keep-original-labels
```

Before training inspect build_summary.json, quality_comparison.csv, resampled/resampling_report.csv and splits/split_manifest.csv. V2 is provisional until uncertain reviews and pose concerns are resolved. Because validation error analysis motivated this review, V2 validation comparisons are exploratory; do not change labels based on predictions. Test metrics remain untouched.

Example training only after checking quality:
```powershell
python -u src/train.py --model gru --device cuda --data-dir data/dataset_v2/normalized --output results/dataset_v2/gru --scheduler cosine --lr 0.0005 --min-lr 0.00001 --epochs 50 --min-epochs 15 --patience 15 --weight-decay 0.001 --batch 16 --grad-clip 1.0 --label-smoothing 0.05 --seed 42
```
