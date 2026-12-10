# Road Damage Classification for Municipal Maintenance

Team G18, ECE 539 Artificial Neural Networks, UW Madison.

This project takes a road photo with a marked damage box, crops the box, names the damage type, and flags the calls a person should check. It uses the RDD2022 dataset (Japan, India, Norway) and four classes: D00 longitudinal crack, D10 transverse crack, D20 alligator crack, D40 pothole.

It is not a detector. The boxes come from the dataset annotations. The only neural part is a ResNet-50 classifier.

## How it works

1. Box and crop: take the annotated box, add a 10% margin, crop a square, resize to 224x224. Not neural.
2. Classifier: ResNet-50 (ImageNet weights) with a new head (2048 to 256 to 4). Layer 4 and the head are trained by us. Neural.
3. Triage: temperature scaling, then a review threshold. Patches below the threshold go to a person, the rest are recorded. Both settings are fitted on the dev set. Not neural.

## Results

Dev set, macro F1, 3 seeds each:

* Frozen backbone (head only): 0.7414 ± 0.0017
* Layer 4 unfrozen: 0.8190 ± 0.0038 (better in all 3 seeds)

Final test set, run once (layer 4, seed 0, settings fitted on dev):

* Macro F1 0.804 (India 0.647, Japan 0.790, Norway 0.720)
* 22.6% of patches sent to review; the accepted ones were 89.3% correct (dev target was 90%)

Details and the exact commands are in `Final/final_test_run.ipynb`.

## Folders

* `P1/` data, patches, splits and label counts
* `P2/` baseline training (frozen backbone)
* `P3/` frozen against layer 4 comparison, error review
* `P4/` calibration, review threshold, pipeline, final test script and results
* `Final/` the notebook that records the final test run

Each folder has its own README.

## Reproducing

1. Get the patches and `P1/splits.csv` (see `P1/README.md`).
2. Install the requirements: `pip install -r P3/requirements.txt` (`P4/plots.py` also needs `reportlab`).
3. Analyze the saved P3 evidence on CPU or reproduce training on a CUDA GPU: see [P3/README.md](P3/README.md). The [P3 notebook](P3/layer4_comparison.ipynb) now defaults to saved-result analysis; full training is an explicit option.
4. Calibrate on dev: `python P4/calibrate.py`.
5. Run the pipeline on dev, then on test (the test run needs `--allow-final-test` and the dev receipt). See `Final/final_test_run.ipynb`.

## Limitations

* India has very few D10 patches (13 in test), so India numbers are noisy.
* D20 alligator cracks are still the weakest class, often labeled as D00.
* The final test was run on a different GPU than the one that produced the dev logits, so the dev check used a relaxed tolerance (0.15). Predicted classes matched on 99.83% of dev patches.
* The temperature, threshold and model choice were all fitted on dev, so dev numbers are optimistic.
* Review routing flags uncertain predictions. It does not measure how severe the damage is.
