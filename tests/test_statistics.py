import json

import numpy as np
import pytest

from motion_blur.metrics import RankedAP, average_precision
from motion_blur.statistics import (
    _ap_decision, _cluster_p_value, _null_signs, analyze_experiment, exact_mcnemar,
    holm_adjust, paired_bootstrap_recall,
)


def frame(frame_id, detections):
    detections = list(detections)
    return {
        "frame_id": frame_id,
        "TP": sum(detections), "FP": 0, "FN": len(detections) - sum(detections), "N": len(detections),
        "per_object": [{"index": i, "depth": 10.0, "detected": bool(d)} for i, d in enumerate(detections)],
        "ranked": [{"score": 0.9, "tp": 1, "fp": 0} for d in detections if d],
    }


def evaluation(method="B0", seed=0, speed=0, exposure=0, status="research"):
    frames = [frame(key, [True, False]) for key in ("000000", "000001")]
    for row in frames:
        row["ap_ranked"] = list(row["ranked"])
    result = {"method": method, "seed": seed, "speed_kmh": speed, "exposure_ms": exposure, "status": status, "protocol_hash": "protocol", "test_manifest_hash": "dataset", "frames": frames, "weights_sha256": f"weights_{'B0' if method == 'P3' else method}_{seed}"}
    if method == "P3":
        result.update(deblur_weights_sha256="restoration_weights", deblurring={"weights_sha256": "restoration_weights", "model_file_sha256": "restoration_source"})
    return result


def test_bootstrap_keeps_frame_pairing_and_seed_pairing():
    left = [[frame("a", [False]), frame("b", [False, False])]] * 3
    right = [[frame("b", [True, True]), frame("a", [True])]] * 3
    result = paired_bootstrap_recall(left, right, replicates=100, seed=7)
    assert result["effect"] == 1
    assert result["ci_lower"] == result["ci_upper"] == 1
    assert result["valid_replicates"] == 100


def test_bootstrap_refuses_mismatched_frames_and_objects():
    with pytest.raises(ValueError, match="same frames"):
        paired_bootstrap_recall([[frame("a", [True])]], [[frame("b", [True])]])
    with pytest.raises(ValueError, match="Ground-truth"):
        paired_bootstrap_recall([[frame("a", [True])]], [[frame("a", [True, False])]])


def test_exact_mcnemar_and_zero_discordance():
    left = [frame("a", [False] * 10)]
    right = [frame("a", [True] * 10)]
    result = exact_mcnemar(left, right)
    assert result["gained"] == 10
    assert result["lost"] == 0
    assert result["p_value"] == pytest.approx(2 / 2**10)
    assert exact_mcnemar(left, left)["p_value"] == 1.0


def test_mcnemar_refuses_object_id_mismatch_even_if_counts_match():
    left = frame("a", [True])
    right = frame("a", [True])
    right["per_object"][0]["index"] = 17
    with pytest.raises(ValueError, match="Ground-truth"):
        exact_mcnemar([left], [right])


def test_holm_adjustment_is_monotone_in_sorted_order():
    assert holm_adjust([0.04, 0.01, 0.03]) == pytest.approx([0.06, 0.03, 0.06])
    assert holm_adjust([]) == []
    with pytest.raises(ValueError):
        holm_adjust([np.nan])


def test_missing_runs_produce_incomplete_not_fabricated_results(tmp_path):
    inputs, outputs = tmp_path / "evaluations", tmp_path / "analysis"
    inputs.mkdir()
    (inputs / "b0.json").write_text(json.dumps(evaluation()), encoding="utf-8")
    result = analyze_experiment(inputs, outputs, bootstrap_replicates=10, frame_groups={"000000": "a", "000001": "b"})
    assert result["status"] == "incomplete"
    assert result["evaluation_count"] == 1
    assert result["comparisons"] == []
    assert all(h["status"] == "incomplete" for h in result["hypotheses"].values())
    assert (outputs / "analysis.json").exists()


def test_synthetic_evaluations_require_explicit_opt_in(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "smoke.json").write_text(json.dumps(evaluation(status="synthetic_smoke")))
    with pytest.raises(ValueError, match="Synthetic"):
        analyze_experiment(inputs, tmp_path / "out")
    result = analyze_experiment(inputs, tmp_path / "out", allow_synthetic=True)
    assert result["data_status"] == "synthetic_smoke"
    assert all(h["status"] == "synthetic_only" for h in result["hypotheses"].values())


def test_resource_pilot_is_excluded_from_hypothesis_analysis(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "pilot.json").write_text(json.dumps(evaluation(status="resource_pilot")), encoding="utf-8")
    with pytest.raises(ValueError, match="pilot"):
        analyze_experiment(inputs, tmp_path / "out", allow_synthetic=True)


def test_complete_condition_grid_is_distinct_from_confirming_hypotheses(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    conditions = [(0, 0)] + [(v, t) for v in (15, 30, 45, 60, 90, 120) for t in (20, 33)]
    for method in ("B0", "P1", "P2", "P3"):
        for seed in (0, 1, 2):
            for speed, exposure in conditions:
                record = evaluation(method=method, seed=seed, speed=speed, exposure=exposure)
                (inputs / f"{method}_{seed}_{speed}_{exposure}.json").write_text(json.dumps(record))
    result = analyze_experiment(inputs, tmp_path / "out", bootstrap_replicates=10,
                                frame_groups={"000000": "a", "000001": "b"})
    assert result["status"] == "complete"
    assert result["evaluation_count"] == 156
    assert result["missing"] == []
    assert len(result["comparisons"]) == 10
    assert all(h["status"] == "not_confirmed" for h in result["hypotheses"].values())
    assert result["hypotheses"]["H2"]["clean_AP50"]["status"] == "noninferior"


@pytest.mark.parametrize("field,value", [("protocol_hash", "different"), ("test_manifest_hash", "different"), ("status", "synthetic_smoke")])
def test_never_mix_protocols_datasets_or_synthetic_status(tmp_path, field, value):
    first = evaluation()
    second = evaluation(seed=1)
    second[field] = value
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for i, record in enumerate([first, second]):
        (inputs / f"{i}.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Cannot mix"):
        analyze_experiment(inputs, tmp_path / "out", allow_synthetic=True)


@pytest.mark.parametrize("changed_field", ["weights", "source"])
def test_never_mix_p3_restoration_weights_or_implementation(tmp_path, changed_field):
    first = evaluation(method="P3", speed=60, exposure=20)
    second = evaluation(method="P3", speed=90, exposure=20)
    if changed_field == "weights":
        second["deblur_weights_sha256"] = "other_weights"
        second["deblurring"]["weights_sha256"] = "other_weights"
    else:
        second["deblurring"]["model_file_sha256"] = "other_source"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for i, record in enumerate([first, second]):
        (inputs / f"{i}.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="restoration"):
        analyze_experiment(inputs, tmp_path / "out")


def test_p3_must_reuse_baseline_detector_weights(tmp_path):
    first = evaluation()
    second = evaluation(method="P3")
    second["weights_sha256"] = "different_detector"
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for i, record in enumerate([first, second]):
        (inputs / f"{i}.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Detector weights"):
        analyze_experiment(inputs, tmp_path / "out")


@pytest.mark.parametrize("updates", [{"method": "other"}, {"seed": 99},
                                    {"speed_kmh": 0, "exposure_ms": 20},
                                    {"speed_kmh": 80, "exposure_ms": 20}])
def test_reject_unapproved_methods_seeds_and_conditions(tmp_path, updates):
    record = evaluation()
    record.update(updates)
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "record.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Unapproved|Noncanonical"):
        analyze_experiment(inputs, tmp_path / "out")


def test_ground_truth_population_must_match_even_in_descriptive_conditions(tmp_path):
    first, second = evaluation(), evaluation(seed=1, speed=15, exposure=33)
    second["frames"][0]["per_object"][0]["depth"] = 25.0
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for index, record in enumerate([first, second]):
        (inputs / f"{index}.json").write_text(json.dumps(record))
    with pytest.raises(ValueError, match="Ground-truth frames"):
        analyze_experiment(inputs, tmp_path / "out")


def test_bootstrap_checks_object_ids_across_seeds_with_equal_counts():
    left = [[frame("a", [True])], [frame("a", [True])]]
    right = [[frame("a", [True])], [frame("a", [True])]]
    for rows in (left[1], right[1]):
        rows[0]["per_object"][0]["index"] = 100
    with pytest.raises(ValueError, match="Ground-truth"):
        paired_bootstrap_recall(left, right)


@pytest.mark.parametrize("mutation", ["duplicate_object", "TP", "FN", "ranked", "depth"])
def test_reject_internally_inconsistent_frame_counts(tmp_path, mutation):
    record = evaluation()
    row = record["frames"][0]
    if mutation == "duplicate_object":
        row["per_object"][1]["index"] = row["per_object"][0]["index"]
    elif mutation in {"TP", "FN"}:
        row[mutation] += 1
    elif mutation == "ranked":
        row["ranked"] = []
    else:
        row["per_object"][0]["depth"] = -1
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "record.json").write_text(json.dumps(record))
    with pytest.raises(ValueError):
        analyze_experiment(inputs, tmp_path / "out")


def test_expected_test_frame_inventory_cannot_be_shortened(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "record.json").write_text(json.dumps(evaluation()))
    with pytest.raises(ValueError, match="expected test frames"):
        analyze_experiment(inputs, tmp_path / "out", expected_frame_ids=["000000", "000001", "000002"])


@pytest.mark.parametrize("argument", ["expected_protocol_hash", "expected_test_manifest_hash"])
def test_analysis_checks_identity_against_callers_trusted_protocol(tmp_path, argument):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    (inputs / "record.json").write_text(json.dumps(evaluation()))
    with pytest.raises(ValueError, match="different expected"):
        analyze_experiment(inputs, tmp_path / "out", **{argument: "another"})


def test_one_seed_cannot_confirm_research_hypothesis(tmp_path):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    clean = evaluation()
    blurred = evaluation(speed=90, exposure=20)
    groups = {f"{i:06d}": str(i) for i in range(8)}
    clean["frames"] = [frame(key, [True]) for key in groups]
    blurred["frames"] = [frame(key, [False]) for key in groups]
    for index, record in enumerate([clean, blurred]):
        (inputs / f"{index}.json").write_text(json.dumps(record))
    result = analyze_experiment(inputs, tmp_path / "out", expected_seeds=(0,), bootstrap_replicates=10,
                                frame_groups=groups)
    assert result["comparisons"][0]["effect"] == 1.0
    assert result["comparisons"][0]["all_seeds_significant"]
    assert result["hypotheses"]["H1"]["status"] == "incomplete"
    assert result["comparisons"][0]["status"] == "incomplete"


def test_many_objects_in_one_drive_do_not_create_independent_evidence():
    signs, exhaustive = _null_signs(2, 0)
    assert _cluster_p_value(np.array([100, 100, 0]), np.array([0, 0, 1]), signs, exhaustive) == 1


def test_cluster_bootstrap_keeps_frames_from_the_same_drive_together():
    left = [[frame("a", [False]), frame("b", [True]), frame("c", [False, True])]]
    right = [[frame("a", [True]), frame("b", [False]), frame("c", [True, False])]]
    result = paired_bootstrap_recall(left, right, frame_groups={"a": "one", "b": "one", "c": "two"})
    assert result["effect"] == result["ci_lower"] == result["ci_upper"] == 0


def test_weighted_ap_repeats_predictions_and_ground_truth_together():
    rows = [frame("a", [True]), frame("b", [False])]
    rows[1]["ap_ranked"] = [{"score": 0.95, "tp": 0, "fp": 1}]
    assert RankedAP(rows).compute(np.array([3, 1])) == pytest.approx(average_precision([rows[0]] * 3 + [rows[1]]))
    assert RankedAP(rows).compute(np.array([3, 1])) != pytest.approx(np.mean([average_precision(row) for row in [[rows[0]], [rows[1]]]]))


@pytest.mark.parametrize("lower,upper,expected", [
    (-.01, .03, "noninferior"), (-.03, -.015, "inferior"), (-.03, .005, "inconclusive"),
])
def test_ap_noninferiority_uses_interval_against_margin(lower, upper, expected):
    assert _ap_decision(lower, upper) == expected


def test_research_analysis_requires_test_drive_provenance(tmp_path):
    (tmp_path / "result.json").write_text(json.dumps(evaluation()))
    with pytest.raises(ValueError, match="original test drive"):
        analyze_experiment(tmp_path, tmp_path / "out")


def test_hypothesis_decisions_require_ap_margin_and_every_comparison(tmp_path):
    groups = {f"{i:06d}": f"drive{i}" for i in range(8)}
    for seed in (0, 1, 2):
        for method, speeds in (("B0", (0, 60, 90, 120)), ("P1", (0, 60, 90, 120)),
                               ("P2", (60, 90, 120)), ("P3", (60, 90, 120))):
            for speed in speeds:
                record = evaluation(method, seed, speed, 20 if speed else 0)
                rows = []
                for index, key in enumerate(groups):
                    hits = 100 if (method == "B0" and speed == 0 or method == "P1"
                                   or method == "P3" and speed == 120) else 0
                    if method == "P1" and speed == 0 and index == 7:
                        hits -= 7
                    row = frame(key, [True] * hits + [False] * (100 - hits))
                    row["ap_ranked"] = row["ranked"]
                    rows.append(row)
                record["frames"] = rows
                (tmp_path / f"{method}_{seed}_{speed}.json").write_text(json.dumps(record))
    result = analyze_experiment(tmp_path, tmp_path / "out", frame_groups=groups)
    assert result["hypotheses"]["H1"]["status"] == "confirmed"
    h2 = result["hypotheses"]["H2"]
    assert all(row["status"] == "confirmed" for row in result["comparisons"] if row["hypothesis"] == "H2")
    assert h2["status"] == "inconclusive"
    ap = h2["clean_AP50"]
    assert ap["effect"] == pytest.approx(-1 / 101)
    assert ap["ci_lower"] < ap["margin"] < ap["ci_upper"]
    assert result["hypotheses"]["H3"]["status"] == "not_confirmed"
    failed_h3 = [r["label"] for r in result["comparisons"] if r["hypothesis"].startswith("H3")
                 and r["status"] != "confirmed"]
    assert failed_h3 == ["H3_P3: P1(120) - P3(120), t=20"]
