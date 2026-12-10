# P3: ResNet-50 layer4 fine-tuning comparison

P3 is John Woo's assigned contribution to Group 18's road-damage classification project. It asks whether adapting the final ResNet stage improves classification over training only a new classification head. Both configurations are trained from ImageNet initialization under matched conditions, using paired seeds **0, 1, 2**. Architecture selection uses development macro F1; seed **0** was specified in advance for the P4 handoff.

The saved comparison reports **0.7414 ± 0.0017** dev macro F1 for the frozen backbone and **0.8190 ± 0.0038** for layer4 fine-tuning: **+7.76 percentage points**. These are means and sample standard deviations across three runs, not confidence intervals.

## Contribution and evidence

Git records commit [`722c9e5`](https://github.com/laasya-b/road-damage-classification/commit/722c9e5), dated November 22, 2026, under John Woo, with the paired experiment runner, summary/error-review scripts, notebook, tests, and saved development evidence. This is evidence of the committed P3 work; it does not establish who wrote every individual line, the precise dates of earlier attempts, or personal troubleshooting experiences.

The supplied chat-context handoff was used to identify the contribution scope. Repository code, result tables and Git history were checked directly. No individual hardware claims, unsuccessful attempts, or additional personal authorship claims were inferred from the handoff.

The current local extension makes the notebook usable on CPU for saved-result analysis, adds a repeatable evidence audit and corruption tests, and expands this guide. It does not represent a new six-model training experiment.

## Where P3 fits

| Component | Responsibility | Interface with P3 |
|---|---|---|
| P1 | Prepare annotated crops and photo-disjoint splits | `P1/splits.csv` and external patch archive |
| P2 | ResNet-50 training implementation | `P2/train_baseline.py`, reused unchanged by P3 |
| P3 | Compare frozen vs layer4; inspect errors; select architecture | Selected seed-0 checkpoint and dev scores |
| P4 | Calibrate confidence and route uncertain cases to review | Consumes selected checkpoint/logits and fits settings on dev |
| Final | Record the team's final-test evaluation | Separate from P3's dev comparison |

Inputs are **cropped annotated damage patches**, not full-image detections. Classes are D00 longitudinal crack, D10 transverse crack, D20 alligator crack, and D40 pothole. P1 adds a 10% crop margin and resizes patches to 224×224. The fixed split has **6,000 train / 5,161 dev / 4,950 test** patches; source-photo membership is disjoint. Training is capped at 1,500 patches per class, while dev and test keep their observed class distributions.

## Model and experimental controls

ResNet-50 produces 2,048 features. Its replacement head is `Linear(2048, 256) → ReLU → Dropout(0.3) → Linear(256, 4)`.

| Setting | Frozen baseline | Layer4 comparison |
|---|---|---|
| Initialization | ImageNet `IMAGENET1K_V2` | Same weights and paired seed |
| Trainable parameters | Classification head | Layer4 and classification head |
| Earlier BatchNorm statistics | Frozen in eval mode | Frozen in eval mode |
| Layer4 BatchNorm statistics | Frozen in eval mode | Updated in train mode |
| Optimizer | AdamW | AdamW |
| Head learning rate | 0.001 | 0.001 |
| Layer4 learning rate | Inactive | 0.0001 |
| Weight decay | 0.0001 | 0.0001 |
| Batch size | 32 | 32 |
| Epoch budget / patience | 20 / 5 | 20 / 5 |
| Checkpoint criterion | Highest dev macro F1 | Highest dev macro F1 |
| Seeds | 0, 1, 2 | 0, 1, 2 |

Both variants start from ImageNet weights; the layer4 run does **not** resume from the trained frozen checkpoint. Shared controls include split, head initialization, augmentations, class-weighted cross-entropy, normalization, and stopping rule. Actual best and stopping epochs can differ. In this split, all training class counts are 1,500, so the computed inverse-frequency loss weights are all one.

Train transforms use horizontal/vertical flips, rotations up to 10 degrees, brightness variation of 20%, and ImageNet normalization. There are no 90-degree rotations because these can exchange longitudinal/transverse crack semantics. Dev transforms resize and normalize without random augmentation.

Earlier layers retain general pretrained features; adapting layer4 lets later features respond to road textures and damage shapes. The smaller layer4 learning rate limits how quickly pretrained features change. Freezing `requires_grad` alone does not freeze BatchNorm running statistics: `set_train_mode` also keeps earlier stages in eval mode.

## Run the notebook locally on CPU

Use Python 3.12, which was used for the local verification. From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r P3/requirements-notebook.txt
python -m ipykernel install --user --name road-damage-p3 --display-name "Road damage P3"
python -m jupyterlab P3/layer4_comparison.ipynb
```

Choose the `Road damage P3` kernel and run all cells. Default `MODE='analysis'` reads the committed tables, checks them, and displays the saved report, learning curves, confusion matrices and error thumbnails. No Google Drive login, patch archive, CUDA GPU, pretrained-weight download or final-test inference is needed in this mode. The displayed learning curves are historical plots, not training performed by this notebook execution.

If Jupyter starts outside the checkout, set `P3_REPO` to its absolute path before launching. `P3_MODE=analysis` explicitly selects the default mode.

For batch execution after registering the kernel:

```bash
python - <<'PY'
from pathlib import Path
import nbformat
from nbclient import NotebookClient
path = Path('P3/layer4_comparison.ipynb')
notebook = nbformat.read(path, as_version=4)
NotebookClient(notebook, timeout=180, kernel_name='road-damage-p3',
               resources={'metadata': {'path': str(Path.cwd())}}).execute()
nbformat.write(notebook, 'P3/layer4_comparison.executed.ipynb')
PY
```

`requirements.txt` contains the training/analysis dependencies; `requirements-notebook.txt` adds the Jupyter tools. Versions are unpinned, so retain the run manifest for reproducibility and use a new output directory if the environment changes. `environment.txt` is the historical environment record, not a lockfile for this machine.

## Audit saved results without opening Jupyter

```bash
python P3/verify_results.py --out P3/results/local_verification.json
python -m unittest discover -s P3 -p 'test*.py' -v
```

The audit fails with a specific `ValueError` if evidence is inconsistent. It checks:

- SHA-256 hashes of the committed split and unchanged P2 trainer against the historical manifest.
- Unique patch membership, source-photo separation, and split counts.
- Exact dev row identity and finite selected logits; saved predictions must match argmax.
- Seed-0 macro F1, accuracy, recalls, country F1 and selected confusion matrix, recomputed from predictions.
- Complete paired seeds, mean/sample standard deviation for every saved aggregate metric, and paired differences.
- Architecture selection, prespecified handoff seed, and corrected/regressed cases.

`local_verification.json` records **this audit's scope and package versions**. `verification.json` remains the **original training verification record**. Locally available evidence permits prediction-level recomputation for both seed-0 variants and aggregate consistency checks for seeds 1 and 2. Their raw logits, all checkpoints, and training histories are not committed, so this audit cannot independently recheck all six prediction sets, best epochs, or unchanged checkpoint tensors. It reads test membership from the CSV to check separation; it never loads test images.

The seven tests cover split leakage/missing files, paired initialization and BatchNorm behavior, complete-pair reporting, successful saved-evidence validation, and rejection of modified logits, a missing run, or incorrect error-transition status. Tests instantiate untrained models without downloading weights.

## Reproduce full training on a CUDA GPU

Install a CUDA-enabled, mutually compatible PyTorch/torchvision pair for your machine, then install `P3/requirements-notebook.txt`. The local CPU-only environment can analyze evidence but cannot run the full P3 runner.

Download the team's [patch archive](https://drive.google.com/file/d/17hruEEXaUr4MFu_HD6nwN9BnqPYTB3gk/view). Extract it and locate the directory directly containing `India/`, `Japan/`, and `Norway/`; paths in `P1/splits.csv` are relative to that directory. Use the committed split unchanged.

```bash
python P3/run_comparison.py --data-root /absolute/path/to/patches --check-only
python P3/run_comparison.py --data-root /absolute/path/to/patches --out P3/runs
```

`--data-root` locates images. `--check-only` validates split separation, class coverage and train/dev file existence, then exits before requiring CUDA. `--out` selects the directory for six run subfolders and the manifest. Test file contents are never accessed by P3. Training downloads ImageNet weights if they are not cached.

For a completed or interrupted experiment:

```bash
python P3/run_comparison.py --data-root /absolute/path/to/patches --out P3/runs --resume
```

`--resume` skips a completed run only when its expected artifacts exist and the experiment manifest matches the split/trainer hashes, hyperparameters, seeds, workers, versions, data root and device information. An interrupted individual run restarts from initialization; optimizer state is not resumed. Use a fresh `--out` directory if provenance changes. Defaults are `--seeds 0 1 2 --epochs 20 --patience 5 --workers 2`. Changing these creates a different experiment.

The runner regenerates `P3/results/` after all pairs finish. Back up historical results before starting an explicit new training experiment. Large checkpoints remain in ignored `P3/runs/`; a different `--out` outside that folder needs its own ignore rule.

For the same workflow inside the notebook, select `P3_MODE=train` before starting the kernel or edit `MODE` in its first code cell. Set `P3_DATA_ROOT` and optionally `P3_RUNS`. On Colab choose a GPU runtime; if no data root is supplied, the training setup installs `gdown`, downloads/extracts the archive with a path traversal check, discovers the patch root, and mounts Drive for persistent run outputs. Colab must use a checkout containing the updated P3 files. The GPU training branch was not executed during this CPU analysis run.

## Results and interpretation

| Seed | Frozen macro F1 | Layer4 macro F1 | Change (points) | D40 recall change (points) |
|---|---:|---:|---:|---:|
| 0 | 0.7409 | 0.8166 | +7.57 | +6.21 |
| 1 | 0.7400 | 0.8170 | +7.70 | +0.61 |
| 2 | 0.7432 | 0.8234 | +8.01 | −2.56 |
| Mean | 0.7414 | 0.8190 | +7.76 | +1.42 |

Mean dev accuracy changes from 74.64% to 82.35%. Mean D40 recall changes from 0.8640 to 0.8782, but seed 2 declines. Macro F1 averages the four class F1 scores equally; it gives smaller classes equal influence rather than allowing the largest class to dominate accuracy.

Architecture selection compares mean dev macro F1, with ties favoring frozen. The selected architecture is layer4; the handoff is the **prespecified seed 0**, not seed 2 despite its higher score. Repeating seeds describes training variability on one split, not uncertainty over new countries or a statistical significance test.

For seed 0:

| Diagnostic | Frozen | Layer4 |
|---|---:|---:|
| D00 predicted as D10 | 395 | 180 |
| D20 predicted as D10 | 217 | 105 |
| D20 predicted as D00 | 109 | 143 |

Fine-tuning corrects **678** previously wrong dev predictions and introduces **268** new errors, a net gain of **410** correct patches. Some incorrect predictions have raw softmax confidence above 0.99. These observations support calibration and human review, but do not establish the visual cause of an error. The highest-confidence error thumbnails are a diagnostic selection, not a random sample.

## Artifacts and P4 handoff

| Path | Purpose |
|---|---|
| `run_comparison.py` | Preflight, manifest, six training runs, summary invocation |
| `summarize.py` | Pair checks, aggregate metrics, architecture/seed selection, report and plots |
| `review_errors.py` | Corrected/regressed comparisons and error thumbnails |
| `verify_results.py` | CPU audit of committed evidence |
| `layer4_comparison.ipynb` | Executed saved-evidence analysis with optional GPU training |
| `results/comparison.csv` | Six individual development run metrics |
| `results/paired_deltas.csv` | Within-seed layer4-minus-frozen differences |
| `results/summary.json` | Aggregates, selection and original provenance |
| `results/selected_dev_logits.csv` | Dev row identity, four logits and prediction for the selected checkpoint |
| `results/selected_dev_metrics.json` | Selected checkpoint's dev metrics and training configuration |
| `results/paired_dev_predictions.csv` | Seed-0 predictions and error-transition status for every dev patch |
| `results/report.md` / `visual_review.md` | Numerical findings and visual diagnostic discussion |
| `results/verification.json` | Historical training verification claims |
| `results/local_verification.json` | Current audit result with explicit limits |
| `runs/<variant>_seed<seed>/` | Ignored checkpoints, histories, metrics, logits and training logs |

P4 needs `runs/layer4_seed0/best_model.pt` and the selected dev scores. Original absolute paths in `summary.json` identify the historical machine and will not resolve automatically in a fresh clone. Checkpoint bytes are not on GitHub: obtain the exact original checkpoint from the team or generate a new experiment and recalibrate its outputs. A newly trained checkpoint may differ numerically from the historical handoff.

Temperature and the review threshold must be fitted on dev and frozen before final testing. P3's records correctly say it did not evaluate test images; the **team subsequently completed final testing**, recorded in [the root README](../README.md), [P4](../P4/README.md), and [the final notebook](../Final/final_test_run.ipynb). The team's reported final macro F1 of 0.804 is separate from P3's 0.8190 mean dev score. The historical country scores in P3 are development results and must not be relabeled as final-test results.

If all original run directories and images are available, regenerate diagnostics with:

```bash
python P3/summarize.py --runs P3/runs --out P3/results
```

This command requires per-run histories/metrics/logits; the committed result tables alone cannot recreate training curves or missing checkpoints. Error thumbnails additionally require the manifest's patch root to be available.

## Local execution record and troubleshooting

On December 9, 2026, the repository was cloned from `origin/main` at `89219cd`. The existing local Python 3.12.3 environment had CPU-only PyTorch `2.15.0+cpu`. The saved-evidence audit and all seven tests passed. The analysis notebook was executed with a real Jupyter kernel, with outputs saved in the notebook. No full training or new final-test inference was performed. Exact audit dependency versions are in `results/local_verification.json`.

- **Notebook cannot locate repository:** launch Jupyter from this checkout or set `P3_REPO` before launching.
- **Missing import:** install `requirements-notebook.txt` in the environment selected by the notebook kernel.
- **CUDA unavailable:** use analysis mode, or switch to a compatible GPU environment for full training.
- **Missing train/dev files:** check the extracted archive nesting and run `--check-only` with the correct root.
- **Provenance changed on resume:** use a new output directory; do not edit the old manifest to bypass the check.
- **Old checkpoint path missing:** retrieve the actual team checkpoint; the JSON path is not a model download.
- **Read-only Matplotlib cache:** set `MPLCONFIGDIR` to a writable directory before launching Python.

## Sources

The implementation and checked-in evidence are the primary sources for these results. Dataset preparation is described in [P1/README.md](../P1/README.md), and the common trainer is [P2/train_baseline.py](../P2/train_baseline.py). For integrated calibration and final evaluation, see [P4/README.md](../P4/README.md) and [Final/final_test_run.ipynb](../Final/final_test_run.ipynb).
