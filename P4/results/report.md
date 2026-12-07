# P4: Calibration, triage, and integration

Workspace: P4. Selected model: P3 layer4 seed 0, best epoch 4.

All numbers below use the same 5,161 development patches used for temperature fitting and threshold selection. They are tuning diagnostics, not held-out performance estimates. P4 has not evaluated final-test images.

## Calibration

Temperature T = **1.32509450**, fitted by minimizing unweighted dev negative log likelihood. Inference uses softmax(logits / T). The positive temperature preserves every predicted class.

| Dev metric | Raw | Calibrated |
|---|---:|---:|
| accuracy | 0.821159 | 0.821159 |
| macro_f1 | 0.816582 | 0.816582 |
| nll | 0.506916 | 0.486324 |
| ece_15 | 0.045495 | 0.012299 |
| brier_multiclass | 0.263829 | 0.260044 |

ECE uses 15 equal-width confidence bins, weighted by patch count. Brier is the mean sum of squared probability errors across four classes.

## Provisional review policy

Target: at least 90% empirical accuracy among accepted dev predictions, with at least 100 accepted examples. Choose the feasible threshold with the most accepted predictions; tied confidence values are kept together.

Status: **target_met**. Review if calibrated confidence < **0.66090418**. If no threshold is feasible, the script routes every case to review using a threshold just above 1.

Accepted: **3,957 / 5,161** (76.67%). Review: **1,204** (23.33%).
Accepted accuracy: **90.02%**.
Flagged fraction of all classification errors: **57.20%**.

| Country | Accepted | Review fraction | Accepted accuracy |
|---|---:|---:|---:|
| India | 731 | 24.87% | 90.83% |
| Japan | 1816 | 26.24% | 88.38% |
| Norway | 1410 | 18.31% | 91.70% |

A global accuracy target is not a per-country guarantee. The country/class breakdown and pothole routing metrics are in metrics.json. Human-review outcomes have not been measured; flagged cases are not assumed to be corrected.

## Integration status

Verified: selected saved dev logits -> calibrated probabilities -> review decision -> CSV with metadata. Actual image -> classifier inference is implemented but remains unverified until John supplies the exact layer4 seed-0 checkpoint and image files. The pipeline checks that dev image inference reproduces selected scores before issuing a checkpoint validation receipt for the team's final run.

Inputs: precomputed P1 patches, or source photos plus supplied P1 boxes. This is an annotated-box workflow, not an automatic detector. Triage routes uncertain predictions to inspection; it does not estimate damage severity or repair urgency. Calibration and rule-based triage do not add a second distinct neural job; the instructor's architecture feedback still requires a team-level decision.

## Method reference

Guo et al., On Calibration of Modern Neural Networks, ICML 2017. https://proceedings.mlr.press/v70/guo17a.html
