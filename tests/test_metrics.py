from dataclasses import dataclass

import numpy as np
import pytest

from motion_blur.metrics import RankedAP, average_precision, evaluate_frame, summarize_frames


@dataclass
class Object:
    index: int
    bbox: tuple
    depth: float = 10.0
    evaluable: bool = True
    ignored: bool = False


def test_greedy_match_prioritizes_evaluable_and_counts_duplicates():
    objects = [Object(0, (0, 0, 30, 30)), Object(1, (0, 0, 30, 30), evaluable=False, ignored=True)]
    result = evaluate_frame(objects, np.array([[0, 0, 30, 30], [0, 0, 30, 30]]), np.array([0.9, 0.8]))
    assert (result["TP"], result["FP"], result["FN"]) == (1, 1, 0)
    assert result["ignored_predictions"] == 0


def test_unmatched_ignore_is_neither_true_nor_false_positive():
    objects = [Object(0, (0, 0, 30, 30), evaluable=False, ignored=True)]
    result = evaluate_frame(objects, np.array([[0, 0, 30, 30], [50, 50, 70, 70]]), np.array([0.9, 0.8]))
    assert result["N"] == 0
    assert result["TP"] == 0
    assert result["FP"] == 1
    assert result["recall"] is None
    assert result["ignored_predictions"] == 1


def test_large_dontcare_does_not_suppress_a_box_with_only_high_prediction_coverage():
    dontcare = Object(0, (0, 0, 100, 100), evaluable=False, ignored=True)
    result = evaluate_frame([dontcare], np.array([[6, 6, 26, 26]]), np.array([.9]))
    assert result["FP"] == 1
    assert result["ignored_predictions"] == 0


def test_ap_uses_low_confidence_predictions_and_global_score_order():
    objects = [Object(0, (0, 0, 30, 30))]
    high = evaluate_frame(objects, np.array([[0, 0, 30, 30]]), np.array([0.1]))
    low = evaluate_frame(objects, np.array([[0, 0, 30, 30]]), np.array([0.1]), confidence_threshold=0.001)
    high["ap_ranked"] = low["ranked"]
    assert high["recall"] == 0.0
    assert average_precision([high]) == 1.0
    assert summarize_frames([high])["AP50"] == 1.0


def test_coco_101_point_ap_for_one_of_two_objects():
    result = evaluate_frame([Object(0, (0, 0, 30, 30)), Object(1, (50, 50, 80, 80))], np.array([[0, 0, 30, 30]]), np.array([0.9]))
    # При Recall от 0 до 0,50 включительно precision равен 1.
    assert average_precision([result]) == pytest.approx(51 / 101)


def test_equal_scores_are_one_threshold_even_when_a_frame_is_repeated():
    tp = {"score": 0.5, "tp": 1, "fp": 0}
    fp = {"score": 0.5, "tp": 0, "fp": 1}
    row = {"N": 1, "ranked": [tp, fp]}
    reversed_row = {"N": 1, "ranked": [fp, tp]}
    assert average_precision([row]) == 0.5
    assert average_precision([reversed_row]) == 0.5
    assert RankedAP([row]).compute(np.array([2])) == average_precision([row, row]) == 0.5


def test_equal_scores_use_frame_multiplicity_across_frames():
    frame_tp = {"N": 1, "ranked": [{"score": 0.5, "tp": 1, "fp": 0}]}
    frame_fp = {"N": 0, "ranked": [{"score": 0.5, "tp": 0, "fp": 1}]}
    assert RankedAP([frame_fp, frame_tp]).compute(np.array([1, 2])) == pytest.approx(2 / 3)


def test_recall_is_micro_averaged_and_distance_boundaries_are_disjoint():
    first = evaluate_frame([Object(0, (0, 0, 30, 30), depth=20)], np.array([[0, 0, 30, 30]]), np.array([0.9]))
    second = evaluate_frame([Object(i, (40 * i, 0, 40 * i + 30, 30), depth=40) for i in range(3)], np.empty((0, 4)), np.empty(0))
    summary = summarize_frames([first, second])
    assert summary["recall"] == 0.25
    assert summary["by_distance"]["0-20"]["N"] == 0
    assert summary["by_distance"]["20-40"]["N"] == 1
    assert summary["by_distance"]["40+"]["N"] == 3


def test_empty_and_invalid_predictions():
    assert summarize_frames([])["AP50"] is None
    with pytest.raises(ValueError, match="non-finite"):
        evaluate_frame([], np.array([[0, 0, 1, 1]]), np.array([np.nan]))
    with pytest.raises(ValueError, match="ordered"):
        evaluate_frame([], np.array([[2, 0, 1, 1]]), np.array([0.9]))
