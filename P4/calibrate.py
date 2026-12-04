"""Fit P4 settings on P3's selected dev scores, never on final-test scores."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

try:
    from .calibration import (CLASSES, apply_triage, classification_metrics, fit_temperature,
                              read_logits_csv, reliability_bins, select_threshold, triage_metrics)
    from .pipeline import check_membership, read_partition, write_output
except ImportError:
    from calibration import (CLASSES, apply_triage, classification_metrics, fit_temperature,
                             read_logits_csv, reliability_bins, select_threshold, triage_metrics)
    from pipeline import check_membership, read_partition, write_output


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_csv(path, rows):
    with Path(path).open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def fit(args):
    out = Path(args.out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError("Output directory is nonempty. Use a new --out to preserve fitted settings.")
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    selected = summary["selection"]
    if (selected["variant"], selected["seed"]) != ("layer4", 0):
        raise ValueError("Expected the prespecified P3 layer4 seed-0 handoff.")
    split_hash = sha256(args.splits)
    if split_hash != summary["provenance"]["split_sha256"]:
        raise ValueError("Split hash differs from the P3 experiment. Restore the original splits.csv.")
    expected = read_partition(args.splits, "dev")
    rows, logits, labels = read_logits_csv(args.logits)
    if labels is None:
        raise ValueError("Calibration needs the correct dev labels.")
    check_membership(rows, expected)
    # Require every identifier, not merely valid paths, for this supervised fit.
    if any(any(k not in row for k in ("label", "country", "photo_id")) for row in rows):
        raise ValueError("Calibration inputs require label, country, and photo_id.")
    handoff = json.loads(Path(args.model_metrics).read_text(encoding="utf-8"))
    config = handoff["config"]
    if (config.get("seed"), config.get("unfreeze_layer4"), config.get("hidden"), config.get("dropout")) != (0, True, 256, 0.3):
        raise ValueError("Selected model metrics do not describe the P3 handoff.")
    raw = classification_metrics(logits, labels)
    if not math.isclose(raw["macro_f1"], handoff["macro_f1"], abs_tol=1e-8):
        raise ValueError("Scores do not reproduce the handoff macro-F1.")
    if not math.isclose(raw["accuracy"], handoff["accuracy"], abs_tol=1e-8):
        raise ValueError("Scores do not reproduce the handoff accuracy.")
    temperature = fit_temperature(logits, labels)
    calibrated = classification_metrics(logits, labels, temperature)
    prob, pred, conf, _ = apply_triage(logits, temperature, 0.0)
    threshold, status, sweep = select_threshold(conf, pred == labels, args.target_accuracy, args.min_accepted)
    _, _, _, review = apply_triage(logits, temperature, threshold)
    logits_hash = sha256(args.logits)
    settings = {
        "schema_version": 1, "classes": CLASSES, "temperature": temperature,
        "review_threshold": threshold,
        "model": {"variant": selected["variant"], "seed": selected["seed"],
                  "hidden": config["hidden"], "dropout": config["dropout"], "unfreeze_layer4": True,
                  "checkpoint_source": selected["checkpoint"], "checkpoint_sha256": None,
                  "dev_logits_sha256": logits_hash},
        "selection": {"target_accuracy": args.target_accuracy, "min_accepted": args.min_accepted,
                      "status": status,
                      "rule": "maximum dev coverage with accepted accuracy >= target; equal confidence stays together",
                      "review_rule": "human_review if max(softmax(logits / temperature)) < review_threshold",
                      "scope": "provisional empirical dev policy; not a future-accuracy guarantee"},
        "provenance": {"split_sha256": split_hash, "dev_logits_sha256": logits_hash,
                       "p3_summary_sha256": sha256(args.summary),
                       "model_metrics_sha256": sha256(args.model_metrics),
                       "calibration_code_sha256": sha256(Path(__file__).with_name("calibration.py")),
                       "fit_partition": "dev", "final_test_evaluated_by_p4": False,
                       "temperature_objective": "unweighted mean negative log likelihood",
                       "temperature_bounds": [0.01, 100.0]}}
    groups = {}
    for field in ("country", "label"):
        groups[field] = {}
        for name in sorted({r[field] for r in rows}):
            mask = np.array([r[field] == name for r in rows])
            groups[field][name] = {
                "raw": classification_metrics(logits[mask], labels[mask]),
                "calibrated": classification_metrics(logits[mask], labels[mask], temperature),
                "triage": triage_metrics(pred[mask], labels[mask], review[mask])}
    metrics = {"evaluation_scope": "development fitting/selection diagnostics, not held-out evaluation",
               "temperature": temperature, "review_threshold": threshold,
               "temperature_at_search_boundary": temperature in (0.01, 100.0),
               "raw": raw, "calibrated": calibrated,
               "triage": triage_metrics(pred, labels, review), "groups": groups,
               "selection": settings["selection"], "test_evaluated": False}
    out.mkdir(parents=True, exist_ok=True)
    (out / "settings.json").write_text(json.dumps(settings, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    write_csv(out / "threshold_sweep.csv", sweep)
    bins = []
    for stage, t in (("raw", 1.0), ("calibrated", temperature)):
        p, _, _, _ = apply_triage(logits, t, threshold)
        bins.extend(dict(stage=stage, **row) for row in reliability_bins(p, labels))
    write_csv(out / "reliability_bins.csv", bins)
    write_output(out / "calibrated_dev.csv", rows, logits, settings,
                 {"mode": "logits", "split": "dev", "final_test": False,
                  "checkpoint_verified": False, "source_logits_sha256": logits_hash,
                  "settings_sha256": sha256(out / "settings.json"), "split_sha256": split_hash,
                  "validation_scope": "Saved dev scores only; image inference pending selected checkpoint."})
    (out / "report.md").write_text(make_report(metrics, settings), encoding="utf-8")
    print(json.dumps({"temperature": temperature, "threshold": threshold, "triage": metrics["triage"],
                      "output": str(out), "test_evaluated": False}, indent=2))


def make_report(m, settings):
    triage = m["triage"]
    lines = ["# P4: Calibration, triage, and integration", "",
             "Workspace: P4. Selected model: P3 layer4 seed 0, best epoch 4.", "",
             "All numbers below use the same 5,161 development patches used for temperature fitting and threshold selection. "
             "They are tuning diagnostics, not held-out performance estimates. P4 has not evaluated final-test images.", "",
             "## Calibration", "",
             f"Temperature T = **{m['temperature']:.8f}**, fitted by minimizing unweighted dev negative log likelihood. "
             "Inference uses softmax(logits / T). The positive temperature preserves every predicted class.", "",
             "| Dev metric | Raw | Calibrated |", "|---|---:|---:|"]
    for key in ("accuracy", "macro_f1", "nll", "ece_15", "brier_multiclass"):
        lines.append(f"| {key} | {m['raw'][key]:.6f} | {m['calibrated'][key]:.6f} |")
    lines += ["", "ECE uses 15 equal-width confidence bins, weighted by patch count. Brier is the mean sum of squared probability errors across four classes.",
              "", "## Provisional review policy", "",
              f"Target: at least {settings['selection']['target_accuracy']:.0%} empirical accuracy among accepted dev predictions, "
              f"with at least {settings['selection']['min_accepted']} accepted examples. "
              "Choose the feasible threshold with the most accepted predictions; tied confidence values are kept together.", "",
              f"Status: **{settings['selection']['status']}**. Review if calibrated confidence < **{m['review_threshold']:.8f}**. "
              "If no threshold is feasible, the script routes every case to review using a threshold just above 1.", "",
              f"Accepted: **{triage['accepted']:,} / {triage['count']:,}** ({triage['coverage']:.2%}). "
              f"Review: **{triage['reviewed']:,}** ({triage['review_fraction']:.2%}).",
              f"Accepted accuracy: **{triage['accepted_accuracy']:.2%}**." if triage["accepted_accuracy"] is not None else "No predictions accepted.",
              f"Flagged fraction of all classification errors: **{triage['error_capture_rate']:.2%}**." if triage["error_capture_rate"] is not None else "No classification errors in this set.",
              "", "| Country | Accepted | Review fraction | Accepted accuracy |", "|---|---:|---:|---:|"]
    for country, result in m["groups"]["country"].items():
        t = result["triage"]
        accuracy = f"{t['accepted_accuracy']:.2%}" if t["accepted_accuracy"] is not None else "n/a"
        lines.append(f"| {country} | {t['accepted']} | {t['review_fraction']:.2%} | {accuracy} |")
    lines += ["", "A global accuracy target is not a per-country guarantee. "
              "The country/class breakdown and pothole routing metrics are in metrics.json. "
              "Human-review outcomes have not been measured; flagged cases are not assumed to be corrected.",
              "", "## Integration status", "",
              "Verified: selected saved dev logits -> calibrated probabilities -> review decision -> CSV with metadata. "
              "Actual image -> classifier inference is implemented but remains unverified until John supplies the exact "
              "layer4 seed-0 checkpoint and image files. The pipeline checks that dev image inference reproduces selected "
              "scores before issuing a checkpoint validation receipt for the team's final run.", "",
              "Inputs: precomputed P1 patches, or source photos plus supplied P1 boxes. "
              "This is an annotated-box workflow, not an automatic detector. Triage routes uncertain predictions to "
              "inspection; it does not estimate damage severity or repair urgency. "
              "Calibration and rule-based triage do not add a second distinct neural job; the instructor's architecture "
              "feedback still requires a team-level decision.", "",
              "## Method reference", "",
              "Guo et al., On Calibration of Modern Neural Networks, ICML 2017. "
              "https://proceedings.mlr.press/v70/guo17a.html", ""]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logits", default="P3/results/selected_dev_logits.csv")
    parser.add_argument("--model-metrics", default="P3/results/selected_dev_metrics.json")
    parser.add_argument("--summary", default="P3/results/summary.json")
    parser.add_argument("--splits", default="P1/splits.csv")
    parser.add_argument("--target-accuracy", type=float, default=0.90)
    parser.add_argument("--min-accepted", type=int, default=100)
    parser.add_argument("--out", default="P4/results")
    args = parser.parse_args()
    try:
        fit(args)
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
