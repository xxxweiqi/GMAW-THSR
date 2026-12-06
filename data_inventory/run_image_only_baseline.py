"""Read indexed images in place and run a small weak-label validation baseline."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path
import re

import numpy as np
from PIL import Image
import sklearn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


HERE = Path(__file__).resolve().parent
AUDIT_DIR = HERE / "milestone_20261205" / "raw_index_v2"
IMAGE_PATH = re.compile(r"voltage/images/(LC\d{10})_\d\d_\d\d_\d\d_\d{3}\.jpg")
RESOLUTION = (32, 32)
THRESHOLD = 0.50


def read_manifest(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    seam_roles = {}
    strata = Counter()
    for row in rows:
        image_path, seam, split = row["image_path"], row["seam_id"], row["split"]
        match = IMAGE_PATH.fullmatch(image_path)
        if not match or match.group(1) != seam or image_path in seen or split not in {"train", "val"}:
            raise ValueError(f"Invalid or duplicate train/validation entry: {row}")
        if seam_roles.setdefault(seam, split) != split:
            raise ValueError(f"A weld occurs in both train and validation: {seam}")
        seen.add(image_path)
        row["weak_label"] = int(row["weak_label"])
        if row["weak_label"] not in {0, 1}:
            raise ValueError(f"Invalid weak label for {image_path}")
        for key in ("sampled_class_total", "available_class_total"):
            row[key] = int(row[key])
        if not 1 <= row["sampled_class_total"] <= row["available_class_total"]:
            raise ValueError(f"Invalid sampling totals for {image_path}")
        strata[seam, row["weak_label"]] += 1
    for row in rows:
        if strata[row["seam_id"], row["weak_label"]] != row["sampled_class_total"]:
            raise ValueError(f"Manifest rows do not match sampled count: {row['image_path']}")
    for split in ("train", "val"):
        if {row["weak_label"] for row in rows if row["split"] == split} != {0, 1}:
            raise ValueError(f"Both weak frame classes are required for {split}")
    return rows


def load_features(root, rows):
    image_dir = root / "voltage" / "images"
    if not image_dir.is_dir():
        raise FileNotFoundError(f"Cannot read {image_dir}. Run from a terminal that can open the raw image directory.")
    values = np.empty((len(rows), RESOLUTION[0] * RESOLUTION[1]), dtype=np.uint8)
    for i, row in enumerate(rows):
        path = root / row["image_path"]
        try:
            with Image.open(path) as image:
                downsampled = image.convert("L").resize(RESOLUTION, Image.Resampling.BOX)
                values[i] = np.asarray(downsampled).ravel()
        except OSError as exc:
            raise OSError(f"Cannot decode indexed frame {path}") from exc
        if (i + 1) % 250 == 0:
            print(f"Read {i + 1}/{len(rows)} frames", flush=True)
    return values


def frame_metrics(labels, scores, sampling_weights):
    alarm = scores >= THRESHOLD
    positive = labels == 1
    n_positive = int(positive.sum())
    n_normal = len(labels) - n_positive
    both = bool(n_positive and n_normal)
    return dict(
        sample_count=len(labels), weak_positive=n_positive, weak_normal=n_normal,
        alarmed_weak_positive=int((alarm & positive).sum()), alarmed_weak_normal=int((alarm & ~positive).sum()),
        sampled_weak_auroc=float(roc_auc_score(labels, scores)) if both else None,
        sampled_weak_average_precision=float(average_precision_score(labels, scores)) if both else None,
        sampling_weighted_weak_average_precision=(
            float(average_precision_score(labels, scores, sample_weight=sampling_weights)) if both else None),
    )


def run(source, manifest_path, out):
    if out.exists():
        raise FileExistsError(f"Output path already exists. Choose a new --out: {out}")
    rows = read_manifest(manifest_path)
    print(f"Reading {len(rows)} frames from {source} ...", flush=True)
    features = load_features(source, rows)
    labels = np.array([row["weak_label"] for row in rows])
    validation = np.array([row["split"] == "val" for row in rows])
    weights = np.array([row["available_class_total"] / row["sampled_class_total"] for row in rows])
    train_labels = labels[~validation]
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=1500))
    model.fit(features[~validation], train_labels)
    scores = model.predict_proba(features[validation])[:, 1]
    val_rows = [row for row, flag in zip(rows, validation) if flag]
    val_seams = np.array([row["seam_id"] for row in val_rows])
    val_labels = labels[validation]
    val_weights = weights[validation]
    by_seam = {}
    for seam in sorted(set(val_seams)):
        mask = val_seams == seam
        by_seam[seam] = frame_metrics(val_labels[mask], scores[mask], val_weights[mask])
    summary = dict(
        evidence="real_images_with_weak_frame_labels_on_provisional_validation_welds",
        classifier="standardized 32x32 grayscale full frame; logistic regression C=0.1, balanced training loss",
        sklearn=sklearn.__version__, threshold=THRESHOLD, threshold_source="fixed before validation",
        manifest_sha256=sha256(manifest_path.read_bytes()).hexdigest(),
        train_welds=sorted({row["seam_id"] for row in rows if row["split"] == "train"}),
        train_frames=int(len(train_labels)), validation=frame_metrics(val_labels, scores, val_weights),
        validation_by_seam=by_seam,
        interpretation="Metrics compare sampled archived frame labels. No physical event metrics are computed.",
    )
    out.mkdir(parents=True, exist_ok=False)
    np.savez_compressed(out / "image_features.npz", pixels=features,
                        image_paths=np.array([row["image_path"] for row in rows]))
    with (out / "validation_predictions.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[*val_rows[0], "p_weak_undercut", "alarm_at_0_50"])
        writer.writeheader()
        for row, score in zip(val_rows, scores):
            writer.writerow(dict(row, p_weak_undercut=float(score), alarm_at_0_50=bool(score >= THRESHOLD)))
    (out / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Done. Results: {out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Raw dataset root containing voltage/images")
    parser.add_argument("--manifest", type=Path, default=AUDIT_DIR / "image_feature_manifest.csv")
    parser.add_argument("--out", type=Path, default=AUDIT_DIR / "image_only_v1")
    args = parser.parse_args()
    run(args.source, args.manifest, args.out)
