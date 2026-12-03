"""Метрики по правилам этого эксперимента на KITTI."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import Any

import numpy as np


def box_iou(box: Sequence[float], others: np.ndarray) -> np.ndarray:
    """Вычисляет IoU рамки с набором рамок в координатах xyxy."""
    others = np.asarray(others, dtype=np.float64).reshape(-1, 4)
    if not len(others):
        return np.empty(0, dtype=np.float64)
    box = np.asarray(box, dtype=np.float64)
    intersection = np.maximum(0.0, np.minimum(box[2:], others[:, 2:]) - np.maximum(box[:2], others[:, :2])).prod(axis=1)
    area = np.maximum(0.0, box[2:] - box[:2]).prod()
    areas = np.maximum(0.0, others[:, 2:] - others[:, :2]).prod(axis=1)
    union = area + areas - intersection
    return np.divide(intersection, union, out=np.zeros_like(intersection), where=union > 0)


def evaluate_frame(
    objects: Sequence[Any],
    boxes: np.ndarray,
    scores: np.ndarray,
    *,
    iou_threshold: float = 0.5,
    confidence_threshold: float = 0.25,
    ignore_iou_threshold: float = 0.5,
) -> dict[str, Any]:
    """Сопоставляет оцениваемые рамки первыми. Дубликаты дают FP."""
    if not 0 <= confidence_threshold <= 1:
        raise ValueError("confidence_threshold must lie in [0, 1]")
    if not 0 < iou_threshold <= 1 or not 0 < ignore_iou_threshold <= 1:
        raise ValueError("IoU thresholds must lie in (0, 1]")
    boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 4)
    scores = np.asarray(scores, dtype=np.float64).reshape(-1)
    if len(boxes) != len(scores):
        raise ValueError("Each predicted box must have one confidence score")
    if not np.isfinite(boxes).all() or not np.isfinite(scores).all():
        raise ValueError("Predictions contain non-finite values")
    if np.any((scores < 0) | (scores > 1)):
        raise ValueError("Prediction scores must lie in [0, 1]")
    if np.any(boxes[:, 2:] < boxes[:, :2]):
        raise ValueError("Prediction boxes must be ordered xyxy coordinates")
    evaluable = [obj for obj in objects if obj.evaluable]
    ignored = [obj for obj in objects if obj.ignored]
    gt_boxes = np.asarray([obj.bbox for obj in evaluable], dtype=np.float64).reshape(-1, 4)
    ignore_boxes = np.asarray([obj.bbox for obj in ignored], dtype=np.float64).reshape(-1, 4)
    detected = np.zeros(len(evaluable), dtype=bool)
    ranked: list[dict[str, float | int]] = []
    ignored_predictions = 0
    order = np.argsort(-scores, kind="stable")
    for prediction_index in order:
        score = float(scores[prediction_index])
        if score < confidence_threshold:
            continue
        overlaps = box_iou(boxes[prediction_index], gt_boxes)
        available = np.where(~detected, overlaps, -1.0)
        if len(available) and float(available.max()) >= iou_threshold:
            detected[int(available.argmax())] = True
            ranked.append({"score": score, "tp": 1, "fp": 0})
        elif len(overlaps) and float(overlaps.max()) >= iou_threshold:
            ranked.append({"score": score, "tp": 0, "fp": 1})
        elif len(ignore_boxes) and float(box_iou(boxes[prediction_index], ignore_boxes).max()) >= ignore_iou_threshold:
            ignored_predictions += 1
        else:
            ranked.append({"score": score, "tp": 0, "fp": 1})
    tp = int(detected.sum())
    fp = int(sum(row["fp"] for row in ranked))
    n = len(evaluable)
    return {
        "TP": tp,
        "FP": fp,
        "FN": n - tp,
        "N": n,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / n if n else None,
        "ignored_predictions": ignored_predictions,
        "per_object": [
            {"index": int(obj.index), "depth": float(obj.depth), "detected": bool(found)}
            for obj, found in zip(evaluable, detected, strict=True)
        ],
        "ranked": ranked,
    }


def average_precision(frame_results: Iterable[dict[str, Any]]) -> float | None:
    """Вычисляет AP по общему ранжированию и 101 точке Recall."""
    rows = list(frame_results)
    return RankedAP(rows).compute(np.ones(len(rows), dtype=np.int64))


class RankedAP:
    """Пересчитывает AP с заданной кратностью кадров."""

    def __init__(self, rows: Sequence[dict[str, Any]]) -> None:
        self.objects = np.asarray([row["N"] for row in rows], dtype=np.int64)
        ranked = sorted(
            ((index, entry) for index, row in enumerate(rows)
             for entry in row.get("ap_ranked", row["ranked"])),
            key=lambda item: -item[1]["score"],
        )
        self.frames = np.asarray([index for index, _ in ranked], dtype=np.int64)
        self.tp = np.asarray([entry["tp"] for _, entry in ranked], dtype=np.int64)
        scores = np.asarray([entry["score"] for _, entry in ranked], dtype=np.float64)
        self.score_starts = np.flatnonzero(np.r_[True, scores[1:] != scores[:-1]]) if len(scores) else np.array([], dtype=int)

    def compute(self, multiplicity: np.ndarray) -> float | None:
        n = int(self.objects @ multiplicity)
        if not n or not len(self.frames):
            return None if not n else 0.0
        weights = multiplicity[self.frames]
        totals = np.add.reduceat(weights, self.score_starts)
        hits = np.add.reduceat(weights * self.tp, self.score_starts)
        present = totals > 0
        return _interpolated_ap(totals[present], hits[present], n)


def _interpolated_ap(totals: np.ndarray, hits: np.ndarray, n: int) -> float:
    if not len(totals):
        return 0.0
    tp = np.cumsum(hits, dtype=np.float64)
    recall = tp / n
    precision = tp / np.cumsum(totals, dtype=np.float64)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    samples = np.linspace(0.0, 1.0, 101)
    positions = np.searchsorted(recall, samples, side="left")
    values = np.zeros(101, dtype=np.float64)
    valid = positions < len(precision)
    values[valid] = precision[positions[valid]]
    return float(values.mean())


def summarize_frames(frame_results: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Объединяет результаты кадров и считает Recall по расстояниям."""
    rows = list(frame_results)
    tp = sum(int(row["TP"]) for row in rows)
    fp = sum(int(row["FP"]) for row in rows)
    n = sum(int(row["N"]) for row in rows)
    objects = [obj for row in rows for obj in row["per_object"]]
    bands = [("0-20", 0.0, 20.0), ("20-40", 20.0, 40.0), ("40+", 40.0, float("inf"))]
    by_distance = {}
    for name, lower, upper in bands:
        selected = [obj for obj in objects if lower <= float(obj["depth"]) < upper]
        found = sum(bool(obj["detected"]) for obj in selected)
        by_distance[name] = {"TP": found, "N": len(selected), "recall": found / len(selected) if selected else None}
    return {
        "frames": len(rows),
        "TP": tp,
        "FP": fp,
        "FN": n - tp,
        "N": n,
        "recall": tp / n if n else None,
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "AP50": average_precision(rows),
        "false_positives_per_frame": fp / len(rows) if rows else 0.0,
        "by_distance": by_distance,
    }


evaluate_dataset = summarize_frames
