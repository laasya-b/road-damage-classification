"""Temperature calibration and confidence-based review; NumPy is the only dependency."""
import csv
import math
from pathlib import Path

import numpy as np

CLASSES = ["D00", "D10", "D20", "D40"]


def read_logits_csv(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        required = {"path", *[f"logit_{c}" for c in CLASSES]}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"Missing columns: {sorted(required - set(reader.fieldnames or []))}")
        rows = list(reader)
    if not rows or any(not r["path"] for r in rows):
        raise ValueError("Logits CSV must contain nonempty patch paths.")
    if len({r["path"] for r in rows}) != len(rows):
        raise ValueError("Duplicate patch paths in logits CSV.")
    logits = np.array([[float(r[f"logit_{c}"]) for c in CLASSES] for r in rows], dtype=np.float64)
    validate_logits(logits)
    labels = None
    if any(r.get("label", "") for r in rows):
        if any(r.get("label") not in CLASSES for r in rows):
            raise ValueError("Labels must be complete and use D00/D10/D20/D40.")
        labels = np.array([CLASSES.index(r["label"]) for r in rows], dtype=np.int64)
    pred = logits.argmax(axis=1)
    if any(r.get("pred") and r["pred"] != CLASSES[i] for r, i in zip(rows, pred)):
        raise ValueError("Saved predictions disagree with logits/class order.")
    return rows, logits, labels


def validate_logits(logits):
    if logits.ndim != 2 or logits.shape[1] != len(CLASSES) or len(logits) == 0:
        raise ValueError("Expected a nonempty N x 4 logits array.")
    if not np.isfinite(logits).all():
        raise ValueError("Logits must be finite.")


def probabilities(logits, temperature=1.0):
    logits = np.asarray(logits, dtype=np.float64)
    validate_logits(logits)
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be finite and positive.")
    shifted = (logits - logits.max(axis=1, keepdims=True)) / temperature
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


def nll(logits, labels, temperature=1.0):
    shifted = (logits - logits.max(axis=1, keepdims=True)) / temperature
    return float(np.mean(np.log(np.exp(shifted).sum(axis=1)) - shifted[np.arange(len(labels)), labels]))


def fit_temperature(logits, labels):
    """Minimize unweighted dev NLL over T in [0.01, 100] with golden-section search.

    NLL is convex in inverse temperature; the positive log-T transform preserves
    its unimodal ordering. Include T=1 and both bounds as explicit candidates.
    """
    validate_logits(logits)
    labels = np.asarray(labels)
    if labels.shape != (len(logits),) or not np.isin(labels, range(4)).all():
        raise ValueError("One valid integer label is required per row.")
    lo, hi = math.log(0.01), math.log(100.0)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left, right = hi - ratio * (hi - lo), lo + ratio * (hi - lo)
    fleft, fright = nll(logits, labels, math.exp(left)), nll(logits, labels, math.exp(right))
    for _ in range(100):
        if fleft < fright:
            hi, right, fright = right, left, fleft
            left = hi - ratio * (hi - lo)
            fleft = nll(logits, labels, math.exp(left))
        else:
            lo, left, fleft = left, right, fright
            right = lo + ratio * (hi - lo)
            fright = nll(logits, labels, math.exp(right))
    candidates = [0.01, 1.0, 100.0, math.exp((lo + hi) / 2.0)]
    return min(candidates, key=lambda t: nll(logits, labels, t))


def apply_triage(logits, temperature, review_threshold):
    # nextafter(1, inf) is the documented all-review sentinel.
    if not math.isfinite(review_threshold) or not 0 <= review_threshold <= math.nextafter(1.0, math.inf):
        raise ValueError("Invalid review threshold.")
    prob = probabilities(logits, temperature)
    pred = prob.argmax(axis=1)
    conf = prob.max(axis=1)
    return prob, pred, conf, conf < review_threshold


def select_threshold(confidence, correct, target_accuracy=0.90, min_accepted=100):
    """Maximize dev coverage subject to empirical accepted accuracy; ties stay together."""
    if not 0 < target_accuracy <= 1 or min_accepted < 1:
        raise ValueError("Target must be in (0,1] and min_accepted must be positive.")
    order = np.argsort(-confidence, kind="stable")
    sorted_conf = confidence[order]
    cumulative = np.cumsum(correct[order])
    ends = np.r_[np.flatnonzero(sorted_conf[:-1] != sorted_conf[1:]), len(order) - 1]
    sweep = []
    feasible = []
    total_errors = int((~correct).sum())
    for i in ends:
        count, good = int(i + 1), int(cumulative[i])
        row = {"threshold": float(sorted_conf[i]), "accepted": count,
               "coverage": count / len(order), "review_fraction": 1 - count / len(order),
               "accepted_accuracy": good / count,
               "error_capture_rate": (total_errors - (count - good)) / total_errors if total_errors else None}
        sweep.append(row)
        if count >= min_accepted and good / count >= target_accuracy:
            feasible.append(row)
    if not feasible:
        return math.nextafter(1.0, math.inf), "all_review_no_feasible_threshold", sweep
    return feasible[-1]["threshold"], "target_met", sweep


def reliability_bins(prob, labels, bins=15):
    confidence, correct = prob.max(axis=1), prob.argmax(axis=1) == labels
    indexes = np.minimum((confidence * bins).astype(int), bins - 1)
    rows = []
    for b in range(bins):
        mask = indexes == b
        rows.append({"bin": b, "lower": b / bins, "upper": (b + 1) / bins,
                     "count": int(mask.sum()),
                     "confidence": float(confidence[mask].mean()) if mask.any() else None,
                     "accuracy": float(correct[mask].mean()) if mask.any() else None})
    return rows


def classification_metrics(logits, labels, temperature=1.0):
    prob = probabilities(logits, temperature)
    pred = prob.argmax(axis=1)
    cm = np.bincount(4 * labels + pred, minlength=16).reshape(4, 4)
    tp = np.diag(cm)
    denom = cm.sum(axis=0) + cm.sum(axis=1)
    f1 = np.divide(2 * tp, denom, out=np.zeros(4, dtype=float), where=denom > 0)
    bins = reliability_bins(prob, labels)
    return {"count": len(labels), "accuracy": float((pred == labels).mean()),
            "macro_f1": float(f1.mean()), "nll": nll(logits, labels, temperature),
            "ece_15": sum(b["count"] * abs(b["accuracy"] - b["confidence"]) for b in bins if b["count"]) / len(labels),
            "brier_multiclass": float(np.mean(np.sum((prob - np.eye(4)[labels]) ** 2, axis=1))),
            "recall_per_class": {c: float(tp[i] / cm[i].sum()) if cm[i].sum() else None for i, c in enumerate(CLASSES)},
            "confusion_matrix": cm.tolist()}


def triage_metrics(pred, labels, review):
    correct, accepted = pred == labels, ~review
    errors = ~correct
    potholes = labels == CLASSES.index("D40")
    return {"count": len(labels), "accepted": int(accepted.sum()), "reviewed": int(review.sum()),
            "coverage": float(accepted.mean()), "review_fraction": float(review.mean()),
            "accepted_accuracy": float(correct[accepted].mean()) if accepted.any() else None,
            "error_capture_rate": float(review[errors].mean()) if errors.any() else None,
            "accepted_errors": int((errors & accepted).sum()),
            "pothole_recall_before_triage": float((pred[potholes] == 3).mean()) if potholes.any() else None,
            "potholes_correctly_classified_and_accepted_fraction": float(((pred == 3) & accepted)[potholes].mean()) if potholes.any() else None,
            "pothole_review_fraction": float(review[potholes].mean()) if potholes.any() else None}
