"""Benchmark `negative_prompts` on a TACO subset.

Reports precision / recall / F1 for the positive ontology classes against
ground-truth annotations, plus mean per-image latency. Run with and without
`negative_prompts` to populate the table in the PR description.

Usage:

    pip install -e ..[dev]
    pip install pycocotools tqdm
    # download TACO annotations + images, then:
    python benchmarks/negative_prompts_eval.py \\
        --taco-root /path/to/TACO \\
        --image-list benchmarks/taco_subset.txt \\
        --supervision-version 0.21.0

Pinned for reproducibility:
- seed 42
- GroundingDINO swint_ogc
- supervision (whatever is installed; print the version)
- TACO subset enumerated in benchmarks/taco_subset.txt

Note: this script requires CUDA + GroundingDINO + SAM weights and is not
runnable in CI. It is committed for reproducibility of the PR-description
benchmark numbers.
"""

import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import supervision as sv
from autodistill.detection import CaptionOntology

from autodistill_grounded_sam import GroundedSAM

SEED = 42
POSITIVE_ONTOLOGY = {
    "bottle": "bottle",
    "cup": "cup",
    "bag": "bag",
}
NEGATIVE_PROMPTS = ["ball", "toy", "pinecone", "mulch"]
THRESHOLDS_TO_SWEEP = [0.3, 0.5, 0.7]


def load_ground_truth(taco_root: Path, image_list: list) -> dict:
    """Load TACO annotations indexed by filename, filtered to image_list."""
    ann_path = taco_root / "annotations.json"
    with open(ann_path) as f:
        coco = json.load(f)
    images_by_id = {img["id"]: img for img in coco["images"]}
    cat_by_id = {c["id"]: c["name"].lower() for c in coco["categories"]}
    # Keep only annotations whose category name contains one of our positives
    target_keywords = list(POSITIVE_ONTOLOGY.keys())
    by_filename = {}
    for ann in coco["annotations"]:
        cat = cat_by_id.get(ann["category_id"], "")
        if not any(k in cat for k in target_keywords):
            continue
        img = images_by_id[ann["image_id"]]
        if img["file_name"] not in image_list:
            continue
        x, y, w, h = ann["bbox"]
        by_filename.setdefault(img["file_name"], []).append([x, y, x + w, y + h])
    return by_filename


def evaluate_one(
    base_model: GroundedSAM,
    image_paths: list,
    ground_truth: dict,
    iou_match_threshold: float = 0.5,
) -> dict:
    """Returns precision, recall, F1, mean_latency."""
    tp = fp = fn = 0
    latencies = []
    for img_path in image_paths:
        gt_boxes = np.array(ground_truth.get(img_path.name, []))
        t0 = time.perf_counter()
        detections = base_model.predict(str(img_path))
        latencies.append(time.perf_counter() - t0)

        pred_boxes = detections.xyxy
        if len(pred_boxes) == 0 and len(gt_boxes) == 0:
            continue
        if len(pred_boxes) == 0:
            fn += len(gt_boxes)
            continue
        if len(gt_boxes) == 0:
            fp += len(pred_boxes)
            continue

        # Greedy IoU matching
        from autodistill_grounded_sam.helpers import suppress_by_negative_boxes

        # reuse pairwise IoU from helper context
        iou = _pairwise_iou(pred_boxes, gt_boxes)
        matched_gt = set()
        for pi in range(len(pred_boxes)):
            best_gi = int(np.argmax(iou[pi]))
            if iou[pi, best_gi] >= iou_match_threshold and best_gi not in matched_gt:
                tp += 1
                matched_gt.add(best_gi)
            else:
                fp += 1
        fn += len(gt_boxes) - len(matched_gt)

    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "mean_latency": float(np.mean(latencies)),
    }


def _pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    a = a.astype(np.float64)
    b = b.astype(np.float64)
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / union, 0.0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--taco-root", type=Path, required=True)
    parser.add_argument("--image-list", type=Path, required=True)
    args = parser.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)

    image_names = args.image_list.read_text().strip().splitlines()
    image_paths = [args.taco_root / "images" / n for n in image_names]
    gt = load_ground_truth(args.taco_root, image_names)

    print(f"supervision version: {sv.__version__}")
    print(f"images: {len(image_paths)}, with-gt: {len(gt)}")

    rows = []

    base = GroundedSAM(ontology=CaptionOntology(POSITIVE_ONTOLOGY))
    rows.append(("baseline", evaluate_one(base, image_paths, gt)))

    for thr in THRESHOLDS_TO_SWEEP:
        m = GroundedSAM(
            ontology=CaptionOntology(POSITIVE_ONTOLOGY),
            negative_prompts=NEGATIVE_PROMPTS,
            negative_iou_threshold=thr,
        )
        rows.append((f"thr={thr}", evaluate_one(m, image_paths, gt)))

    # Print table
    print(f"\n{'config':<14} {'prec':>6} {'rec':>6} {'F1':>6} {'lat(s)':>7}")
    for name, r in rows:
        print(
            f"{name:<14} {r['precision']:>6.2f} {r['recall']:>6.2f} "
            f"{r['f1']:>6.2f} {r['mean_latency']:>7.2f}"
        )


if __name__ == "__main__":
    main()
