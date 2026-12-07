"""Apply frozen P4 settings to saved scores or run patches through the P2 model.

Saved-score replay needs only NumPy. Image inference additionally needs the
P3 requirements and the selected checkpoint, neither fetched by this script.
Full photos require supplied boxes; this pipeline does not detect damage.
"""

import argparse
import csv
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np

try:
    from .calibration import CLASSES, apply_triage, read_logits_csv
except ImportError:
    from calibration import CLASSES, apply_triage, read_logits_csv

REPO = Path(__file__).resolve().parents[1]


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def read_settings(path):
    settings = json.loads(Path(path).read_text(encoding="utf-8"))
    if settings.get("schema_version") != 1 or settings.get("classes") != CLASSES:
        raise ValueError("Settings schema or class order differs from this pipeline.")
    temperature = float(settings["temperature"])
    threshold = float(settings["review_threshold"])
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Temperature must be positive and finite.")
    if not np.isfinite(threshold) or not 0 <= threshold <= np.nextafter(1.0, np.inf):
        raise ValueError("Review threshold must be in [0,1] or the explicit all-review sentinel.")
    model = settings.get("model", {})
    if (model.get("variant"), model.get("seed")) != ("layer4", 0):
        raise ValueError("This handoff is specifically P3 layer4 seed 0; recalibrate another model separately.")
    if model.get("hidden") != 256 or model.get("dropout") != 0.3 or model.get("unfreeze_layer4") is not True:
        raise ValueError("Model configuration differs from the P3 selected handoff.")
    return settings


def read_partition(path, split):
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    required = {"path", "label", "country", "photo_id", "split"}
    if not rows or not required.issubset(rows[0]):
        raise ValueError(f"Split CSV requires {sorted(required)} and nonempty rows.")
    photos = {}
    for row in rows:
        photos.setdefault(row["photo_id"], set()).add(row["split"])
    if any(len(parts) != 1 for parts in photos.values()):
        raise ValueError("A source photo crosses partitions.")
    selected = [r for r in rows if r["split"] == split]
    if not selected or len({r["path"] for r in selected}) != len(selected):
        raise ValueError("Selected partition is empty or contains duplicate paths.")
    if any(row["label"] not in CLASSES for row in selected):
        raise ValueError("Unknown class in selected partition.")
    return selected


def check_membership(rows, expected):
    lookup = {r["path"]: r for r in expected}
    if {r["path"] for r in rows} != set(lookup):
        raise ValueError("Scores must cover exactly the declared partition; paths differ.")
    for row in rows:
        for field in ("label", "country", "photo_id"):
            if field in row and row[field] != lookup[row["path"]][field]:
                raise ValueError(f"Metadata mismatch for {row['path']}: {field}.")


def write_output(out, rows, logits, settings, metadata):
    """Preserve input columns, appending calibrated probabilities and triage."""
    out = Path(out)
    meta_path = out.with_suffix(".metadata.json")
    if out.exists() or meta_path.exists():
        raise FileExistsError(f"Output already exists; choose a new --out: {out}")
    probabilities, predicted, confidence, review = apply_triage(
        logits, settings["temperature"], settings["review_threshold"]
    )
    fields = list(rows[0])
    extra = ["predicted_class", "calibrated_confidence", "review_flag", "triage_action"]
    extra += [f"prob_{c}" for c in CLASSES]
    fields += [field for field in extra if field not in fields]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for i, original in enumerate(rows):
            row = dict(original)
            row.update(predicted_class=CLASSES[predicted[i]],
                       calibrated_confidence=float(confidence[i]),
                       review_flag=bool(review[i]),
                       triage_action="human_review" if review[i] else "record_prediction")
            row.update({f"prob_{c}": float(probabilities[i, j]) for j, c in enumerate(CLASSES)})
            writer.writerow(row)
    metadata.update(rows=len(rows), review_count=int(review.sum()),
                    review_rate=float(review.mean()), temperature=settings["temperature"],
                    review_threshold=settings["review_threshold"],
                    rule="human_review if calibrated_confidence < review_threshold",
                    note="Review routing is not a repair-severity or repair-urgency estimate.")
    meta_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    return metadata


def safe_image_path(root, relative):
    root = Path(root).resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Image path leaves --data-root: {relative}")
    if not candidate.is_file():
        raise FileNotFoundError(f"Missing image: {candidate}")
    return candidate


def crop_like_p1(image, box):
    """P1 square crop, 10% context, LANCZOS resize and JPEG quality-95 roundtrip."""
    from PIL import Image

    width, height = image.size
    xmin, ymin, xmax, ymax = (float(box[k]) for k in ("xmin", "ymin", "xmax", "ymax"))
    if not all(np.isfinite([xmin, ymin, xmax, ymax])) or xmax - xmin < 2 or ymax - ymin < 2:
        raise ValueError("Invalid or too-small box.")
    side = min(max(xmax - xmin, ymax - ymin) * 1.10, width, height)
    cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
    x0 = min(max(cx - side / 2, 0), width - side)
    y0 = min(max(cy - side / 2, 0), height - side)
    patch = image.crop((int(x0), int(y0), int(x0 + side), int(y0 + side)))
    patch = patch.resize((224, 224), Image.Resampling.LANCZOS)
    stream = io.BytesIO()
    patch.save(stream, format="JPEG", quality=95)
    stream.seek(0)
    return Image.open(stream).convert("RGB")


def raw_box_lookup(path):
    """Recreate P1 patch indices, including indices skipped for tiny boxes."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        boxes = list(csv.DictReader(stream))
    counters, lookup = {}, {}
    for box in boxes:
        if box["label"] not in CLASSES:
            continue
        key = box["country"], box["photo_id"]
        index = counters.get(key, 0)
        counters[key] = index + 1
        patch = f"{key[0]}/{Path(key[1]).stem}_{index}.jpg"
        lookup[patch] = box
    return lookup


def image_logits(args, settings, rows):
    """Lazy-load torch; use unchanged P2 model and deterministic transforms."""
    try:
        import torch
        from PIL import Image
        sys.path.insert(0, str(REPO))
        from P2.train_baseline import build_model, get_transforms
    except ImportError as exc:
        raise RuntimeError("Image inference needs P3/requirements.txt (PyTorch/torchvision included).") from exc
    config = settings["model"]
    model = build_model(pretrained=False, unfreeze_layer4=config["unfreeze_layer4"],
                        hidden=config["hidden"], dropout=config["dropout"])
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    # weights_only avoids loading arbitrary pickled checkpoint objects.
    state = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    transform = get_transforms(False)
    boxes = raw_box_lookup(args.boxes_csv) if args.boxes_csv else None
    result = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = []
            for row in rows[start:start + args.batch_size]:
                if boxes is None:
                    image_path = safe_image_path(args.data_root, row["path"])
                    with Image.open(image_path) as source:
                        image = source.convert("RGB")
                else:
                    if row["path"] not in boxes:
                        raise ValueError(f"No source box for patch {row['path']}")
                    box = boxes[row["path"]]
                    if box["label"] != row["label"]:
                        raise ValueError(f"Box label differs from partition metadata: {row['path']}")
                    relative = f"{box['country']}/train/images/{box['photo_id']}"
                    with Image.open(safe_image_path(args.data_root, relative)) as source:
                        image = crop_like_p1(source.convert("RGB"), box)
                batch.append(transform(image))
            result.append(model(torch.stack(batch).to(device)).cpu().numpy())
    return np.concatenate(result)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="mode", required=True)
    replay = sub.add_parser("logits", help="Replay the selected dev logits without a GPU.")
    replay.add_argument("--logits", default="P3/results/selected_dev_logits.csv")
    images = sub.add_parser("images", help="Run actual patches, or full photos plus supplied boxes.")
    images.add_argument("--checkpoint", required=True)
    images.add_argument("--data-root", required=True)
    images.add_argument("--split", choices=["dev", "test"], default="dev")
    images.add_argument("--batch-size", type=int, default=32)
    images.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    images.add_argument("--boxes-csv", help="P1 boxes.csv; data-root then contains country/train/images.")
    images.add_argument("--reference-logits", default="P3/results/selected_dev_logits.csv")
    images.add_argument("--checkpoint-validation", help="Receipt from a successful dev image run.")
    images.add_argument("--allow-final-test", action="store_true")
    images.add_argument("--logit-tolerance", type=float, default=None, help="Dev check only: absolute logit tolerance replacing the strict default (1e-3). Also requires 99.5%% same predicted class. Recorded in output metadata.")
    for command in (replay, images):
        command.add_argument("--settings", default="P4/results/settings.json")
        command.add_argument("--splits", default="P1/splits.csv")
        command.add_argument("--out", required=True, help="New CSV path; existing output is never overwritten.")
    args = parser.parse_args()
    try:
        settings = read_settings(args.settings)
        out = Path(args.out)
        if out.exists() or out.with_suffix(".metadata.json").exists():
            raise FileExistsError(f"Choose a new --out; output exists: {out}")
        if settings.get("provenance", {}).get("split_sha256") != sha256(args.splits):
            raise ValueError("P1 split file changed since calibration.")
        metadata = {"mode": args.mode, "settings_sha256": sha256(args.settings),
                    "split_sha256": sha256(args.splits), "final_test": False}
        if args.mode == "logits":
            if sha256(args.logits) != settings["model"]["dev_logits_sha256"]:
                raise ValueError("Replay logits differ from the selected model's calibration inputs.")
            rows, logits, _ = read_logits_csv(args.logits)
            check_membership(rows, read_partition(args.splits, "dev"))
            metadata.update(split="dev", source_logits_sha256=sha256(args.logits),
                            checkpoint_verified=False,
                            validation_scope="Saved logits only; no image/model inference was performed.")
        else:
            if args.batch_size < 1:
                raise ValueError("Batch size must be positive.")
            checkpoint_hash = sha256(args.checkpoint)
            preprocessing = "P1 square crop + JPEG + P2 eval transform" if args.boxes_csv else "P1 precomputed patches + P2 eval transform"
            implementation = {"pipeline_sha256": sha256(__file__),
                              "trainer_sha256": sha256(REPO / "P2" / "train_baseline.py"),
                              "preprocessing": preprocessing,
                              "boxes_sha256": sha256(args.boxes_csv) if args.boxes_csv else None}
            expected_hash = settings["model"].get("checkpoint_sha256")
            if expected_hash and checkpoint_hash != expected_hash:
                raise ValueError("Checkpoint SHA-256 differs from frozen settings.")
            if args.split == "test":
                if not args.allow_final_test or not args.checkpoint_validation:
                    raise ValueError("Test requires --allow-final-test and a dev --checkpoint-validation receipt.")
                receipt = json.loads(Path(args.checkpoint_validation).read_text(encoding="utf-8"))
                for key, value in {"checkpoint_sha256": checkpoint_hash,
                                   "settings_sha256": sha256(args.settings),
                                   "split_sha256": sha256(args.splits),
                                   "checkpoint_verified": True,
                                   "split": "dev", "mode": "images", **implementation}.items():
                    if receipt.get(key) != value:
                        raise ValueError(f"Checkpoint validation receipt mismatch: {key}")
            rows = read_partition(args.splits, args.split)
            logits = image_logits(args, settings, rows)
            if args.split == "dev":
                if sha256(args.reference_logits) != settings["model"]["dev_logits_sha256"]:
                    raise ValueError("Reference logits differ from calibration inputs.")
                reference_rows, reference, _ = read_logits_csv(args.reference_logits)
                check_membership(reference_rows, rows)
                by_path = {r["path"]: reference[i] for i, r in enumerate(reference_rows)}
                reference = np.stack([by_path[r["path"]] for r in rows])
                tol = args.logit_tolerance
                close = (np.allclose(logits, reference, rtol=1e-3, atol=1e-3) if tol is None else
                         np.allclose(logits, reference, rtol=0.0, atol=tol)
                         and (logits.argmax(1) == reference.argmax(1)).mean() >= 0.995)
                if not close:
                    raise ValueError("Checkpoint/preprocessing does not reproduce selected dev logits "
                                     f"(max absolute difference {np.max(np.abs(logits-reference)):.6g}). "
                                     "Confirm the exact P3 layer4 seed-0 checkpoint and patch files.")
            metadata["logit_tolerance"] = args.logit_tolerance if args.split == "dev" else None
            if args.split == "dev" and args.logit_tolerance is not None:
                metadata["dev_max_abs_logit_difference"] = float(np.max(np.abs(logits - reference)))
                metadata["dev_same_class_fraction"] = float((logits.argmax(1) == reference.argmax(1)).mean())
            rows = [dict(row, **{f"logit_{c}": float(logits[i, j]) for j, c in enumerate(CLASSES)})
                    for i, row in enumerate(rows)]
            metadata.update(split=args.split, checkpoint_sha256=checkpoint_hash,
                            checkpoint_verified=True, final_test=args.split == "test",
                            **implementation)
        result = write_output(args.out, rows, logits, settings, metadata)
        print(json.dumps(result, indent=2))
    except (ValueError, KeyError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Error: {exc}\n")


if __name__ == "__main__":
    main()
