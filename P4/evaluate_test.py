"""Metrics from a pipeline.py output CSV (patch scores plus triage decisions).

Run on the single final test output, after all choices are frozen:
    python P4/evaluate_test.py --scores P4/results/test_images.csv --out P4/results/test_metrics.json
It never overwrites an existing --out file, and it only reads a CSV, so it cannot load test images.
Uses the same metric code as the dev diagnostics (calibration.classification_metrics).
"""
import argparse
import json
from pathlib import Path

import numpy as np

try:
    from .calibration import classification_metrics, read_logits_csv, triage_metrics
except ImportError:
    from calibration import classification_metrics, read_logits_csv, triage_metrics


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--scores", required=True, help="CSV written by pipeline.py (needs label, country, logits, review_flag).")
    ap.add_argument("--settings", default="P4/results/settings.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    if out.exists():
        raise SystemExit(f"Refusing to overwrite {out}; choose a new --out.")
    settings = json.loads(Path(args.settings).read_text(encoding="utf-8"))
    T = float(settings["temperature"])
    rows, logits, labels = read_logits_csv(args.scores)
    if labels is None:
        raise SystemExit("Scores CSV has no labels.")
    review = np.array([r["review_flag"] == "True" for r in rows])
    pred = logits.argmax(axis=1)
    result = {"n": len(rows), "temperature": T, "review_threshold": settings["review_threshold"],
              "overall": classification_metrics(logits, labels, T),
              "triage": triage_metrics(pred, labels, review), "per_country": {}}
    for country in sorted({r["country"] for r in rows}):
        m = np.array([r["country"] == country for r in rows])
        result["per_country"][country] = {
            "n": int(m.sum()),
            "metrics": classification_metrics(logits[m], labels[m], T),
            "triage": triage_metrics(pred[m], labels[m], review[m])}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    o, t = result["overall"], result["triage"]
    print(f"n={result['n']}  macro F1 {o['macro_f1']:.4f}  accuracy {o['accuracy']:.4f}")
    print("per country macro F1:", {c: round(v["metrics"]["macro_f1"], 4) for c, v in result["per_country"].items()})
    print(f"review {t['reviewed']} ({t['review_fraction']:.1%}); accepted accuracy {t['accepted_accuracy']:.1%}")


if __name__ == "__main__":
    main()
