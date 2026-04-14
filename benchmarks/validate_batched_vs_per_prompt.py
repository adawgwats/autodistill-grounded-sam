"""Validate: does GroundingDINO `predict_with_classes(classes=[many])` produce
equivalent detections to one call per class?

Compares two modes on a set of outdoor test images:
  A. Batched: one call with all negatives as the classes list
  B. Per-prompt: one call per negative, concatenate results

Reports per-image IoU-match rate between the two bbox sets, plus latency
delta. If batched matches per-prompt within a reasonable threshold (say
IoU >= 0.8 on most matched pairs, with similar count), we ship batched.
If it diverges, we ship per-prompt.

Usage:
    python validate_batched_vs_per_prompt.py --image-dir path/to/images \\
        --negatives "ball,toy,pinecone,mulch"

Not for CI — requires GPU, GroundingDINO weights, SAM weights.
"""

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
import supervision as sv

# Load DINO directly (no SAM needed for this validation — faster)
from autodistill_grounded_sam.helpers import load_grounding_dino


def _pairwise_iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU between two bbox sets, shape (P,4) and (N,4) -> (P,N)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), dtype=np.float64)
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


def run_batched(model, image, prompts, box_thr=0.35, text_thr=0.25):
    t = time.perf_counter()
    det = model.predict_with_classes(
        image=image,
        classes=prompts,
        box_threshold=box_thr,
        text_threshold=text_thr,
    )
    return det.xyxy, time.perf_counter() - t


def run_per_prompt(model, image, prompts, box_thr=0.35, text_thr=0.25):
    t = time.perf_counter()
    all_boxes = []
    for p in prompts:
        det = model.predict_with_classes(
            image=image,
            classes=[p],
            box_threshold=box_thr,
            text_threshold=text_thr,
        )
        if len(det.xyxy):
            all_boxes.append(det.xyxy)
    combined = np.concatenate(all_boxes, axis=0) if all_boxes else np.empty((0, 4))
    return combined, time.perf_counter() - t


def compare_boxes(a: np.ndarray, b: np.ndarray, match_iou: float = 0.5):
    """Count matched vs unmatched boxes between two sets."""
    if len(a) == 0 and len(b) == 0:
        return {"matched": 0, "only_a": 0, "only_b": 0, "mean_iou_matched": 0.0}
    if len(a) == 0:
        return {"matched": 0, "only_a": 0, "only_b": len(b), "mean_iou_matched": 0.0}
    if len(b) == 0:
        return {"matched": 0, "only_a": len(a), "only_b": 0, "mean_iou_matched": 0.0}
    iou = _pairwise_iou(a, b)
    matched = 0
    matched_ious = []
    used_b = set()
    for i in range(len(a)):
        best_j = int(np.argmax(iou[i]))
        if iou[i, best_j] >= match_iou and best_j not in used_b:
            matched += 1
            matched_ious.append(float(iou[i, best_j]))
            used_b.add(best_j)
    return {
        "matched": matched,
        "only_a": len(a) - matched,
        "only_b": len(b) - len(used_b),
        "mean_iou_matched": (float(np.mean(matched_ious)) if matched_ious else 0.0),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--image-dir", type=Path, required=True)
    parser.add_argument(
        "--negatives",
        type=str,
        required=True,
        help="Comma-separated negative prompts",
    )
    parser.add_argument("--match-iou", type=float, default=0.5)
    args = parser.parse_args()

    prompts = [p.strip() for p in args.negatives.split(",") if p.strip()]
    print(f"Negative prompts ({len(prompts)}): {prompts}")

    images = sorted(
        p
        for ext in ("*.jpg", "*.jpeg", "*.png", "*.JPG", "*.JPEG", "*.PNG")
        for p in args.image_dir.glob(ext)
    )
    print(f"Test images: {len(images)}")
    if not images:
        raise SystemExit("No images found.")

    print("Loading GroundingDINO...")
    model = load_grounding_dino()
    print("Loaded.")

    rows = []
    total_batched_t = 0.0
    total_per_t = 0.0
    total_matched = 0
    total_only_a = 0  # in batched, not in per-prompt
    total_only_b = 0  # in per-prompt, not in batched

    for idx, img_path in enumerate(images):
        img = cv2.imread(str(img_path))
        if img is None:
            print(f"  [{idx}] {img_path.name}: failed to read, skipping")
            continue

        a, t_a = run_batched(model, img, prompts)
        b, t_b = run_per_prompt(model, img, prompts)
        cmp = compare_boxes(a, b, match_iou=args.match_iou)

        total_batched_t += t_a
        total_per_t += t_b
        total_matched += cmp["matched"]
        total_only_a += cmp["only_a"]
        total_only_b += cmp["only_b"]

        print(
            f"  [{idx:02d}] {img_path.name[:40]:<40} "
            f"batched={len(a):>3} per_prompt={len(b):>3} "
            f"matched={cmp['matched']:>3} "
            f"only_batched={cmp['only_a']:>3} only_per={cmp['only_b']:>3} "
            f"mean_iou={cmp['mean_iou_matched']:.2f} "
            f"t_b={t_a:.2f}s t_p={t_b:.2f}s"
        )
        rows.append((img_path.name, len(a), len(b), cmp, t_a, t_b))

    n = len(rows)
    print("\n=== SUMMARY ===")
    print(f"Images:             {n}")
    print(f"Total matched:      {total_matched}")
    print(f"Only batched:       {total_only_a}")
    print(f"Only per-prompt:    {total_only_b}")
    agreement = total_matched / max(total_matched + total_only_a + total_only_b, 1)
    print(f"Agreement rate:     {agreement:.1%}")
    print(f"Batched total t:    {total_batched_t:.1f}s")
    print(f"Per-prompt total t: {total_per_t:.1f}s")
    if total_batched_t > 0:
        print(f"Per-prompt overhead: {total_per_t/total_batched_t:.2f}x")

    print("\n=== VERDICT ===")
    if agreement >= 0.80 and total_batched_t < total_per_t:
        print("Batched looks safe: high agreement + faster. Ship batched.")
    elif agreement < 0.60:
        print("Batched diverges substantially. Ship per-prompt to preserve quality.")
    else:
        print("Borderline. Consider per-prompt with a batched fast-path.")


if __name__ == "__main__":
    main()
