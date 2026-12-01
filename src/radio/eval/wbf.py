"""Weighted Boxes Fusion (Solovyev et al., 2021) for merging overlapping boxes across detectors or within one model."""

from __future__ import annotations

import numpy as np

from radio.models.detector import Detection


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def fuse_detections(
    dets_per_model: list[list[Detection]],
    *,
    weights: list[float] | None = None,
    iou_thr: float = 0.55,
    skip_box_thr: float = 0.0,
) -> list[Detection]:
    """Fuse detections from one or more models per concept using Weighted Boxes Fusion.

    When ``len(dets_per_model) == 1``, overlapping boxes of the same concept merge into a weighted consensus box
    while preserving scores. Across ``M`` models with equal weights, consensus boxes keep full average score while
    single-model outliers are scaled by ``1 / M``.
    """
    if not dets_per_model:
        return []
    m = len(dets_per_model)
    w = [1.0] * m if weights is None else list(weights)
    if len(w) != m or sum(w) <= 0:
        raise ValueError("weights must match dets_per_model length and sum to > 0")
    total_w = float(sum(w))

    by_concept: dict[str, list[tuple[float, float, np.ndarray]]] = {}
    for model_idx, dets in enumerate(dets_per_model):
        wm = float(w[model_idx])
        for d in dets:
            if d.score < skip_box_thr:
                continue
            box = np.asarray(d.box_xyxy, dtype=np.float64)
            if box[2] <= box[0] or box[3] <= box[1]:
                continue
            by_concept.setdefault(d.concept, []).append((float(d.score) * wm, wm, box))

    fused: list[Detection] = []
    for concept, items in by_concept.items():
        items.sort(key=lambda t: -t[0])
        clusters: list[dict] = []  # {"weighted_box": [4], "sum_w_score": float, "raw_scores": list[float]}
        for w_score, _wm, box in items:
            best_idx, best_iou = -1, -1.0
            for idx, cl in enumerate(clusters):
                cur_box = cl["weighted_box"] / cl["sum_w_score"] if cl["sum_w_score"] > 0 else cl["weighted_box"]
                iou = _iou(box, cur_box)
                if iou >= iou_thr and iou > best_iou:
                    best_idx, best_iou = idx, iou
            if best_idx >= 0:
                cl = clusters[best_idx]
                cl["weighted_box"] = cl["weighted_box"] + box * w_score
                cl["sum_w_score"] += w_score
                cl["sum_model_w"] += w_score
            else:
                clusters.append({
                    "weighted_box": box * w_score,
                    "sum_w_score": w_score,
                    "sum_model_w": w_score,
                })
        for cl in clusters:
            cbox = cl["weighted_box"] / cl["sum_w_score"] if cl["sum_w_score"] > 0 else cl["weighted_box"]
            score = min(1.0, max(0.0, cl["sum_model_w"] / total_w))
            fused.append(Detection(concept=concept, score=float(score), box_xyxy=tuple(float(v) for v in cbox)))

    fused.sort(key=lambda d: -d.score)
    return fused
