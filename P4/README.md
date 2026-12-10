P4 calibrates the selected classifier's confidence and flags uncertain predictions
for human review. It uses P3's layer4-fine-tuned ResNet-50, seed 0.

Temperature scaling computes `softmax(logits / T)`. The fitted temperature is
**1.3251**, and predictions below **0.6609 confidence** are flagged for review.
Both settings were fitted on development data and frozen before final testing.
Temperature scaling preserves the predicted class; triage determines whether
that prediction is recorded or sent to a person. The review flag represents
prediction uncertainty, not damage severity or repair urgency.

## Results

| Metric | Development | Final test |
|---|---:|---:|
| Patches | 5,161 | 4,950 |
| Overall classification accuracy | 82.12% | 81.03% |
| Calibration error, before -> after (15-bin ECE) | 0.0455 -> 0.0123 | 0.0551 -> 0.0187 |
| Accepted predictions | 3,957 (76.67%) | 3,833 (77.43%) |
| Accuracy among accepted predictions | 90.02% | 89.33% |
| Flagged for review | 1,204 (23.33%) | 1,117 (22.57%) |
| Classification errors flagged | 57.20% | 56.44% |

Development numbers use the original saved scores used for fitting and threshold
selection, so they are tuning diagnostics. The 90% accepted-accuracy target was
a development criterion, not a guarantee: final-test accepted accuracy was
89.33%. Human-review outcomes were not measured, and flagged predictions are
not assumed to have been corrected.


| File | Purpose |
|---|---|
| `calibration.py` | Implements temperature fitting, calibrated probabilities, threshold selection, and metrics. |
| `calibrate.py` | Fits temperature and the review threshold on dev scores and exports JSON/CSV results. |
| `pipeline.py` | Connects saved scores or image inference to calibrated probabilities, predictions, and review flags. |
| `evaluate_test.py` | Calculates overall and per-country metrics from an existing labeled prediction CSV. |
| `plots.py` | Generates development reliability and accuracy/coverage plots from saved results. |
| `test_calibration.py` | Checks numerical behavior, temperature fitting, threshold selection, and input validation. |
| `test_pipeline.py` | Checks output formatting, review routing, split separation, final-test access controls, and crop consistency. |
