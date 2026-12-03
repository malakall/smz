"""Парный бутстреп по поездкам и решения по гипотезам."""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from scipy.stats import binomtest

from .metrics import RankedAP, summarize_frames

AP_MARGIN = -0.01
CLUSTER_RANDOMIZATIONS = 19999


def _frame_map(rows: Sequence[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    result = {str(row["frame_id"]): row for row in rows}
    if len(result) != len(rows):
        raise ValueError("Frame IDs must be unique within one evaluation")
    return result


def _frame_inventory(rows: Sequence[dict[str, Any]]) -> dict[str, tuple[tuple[int, float], ...]]:
    """Сверяет состав объектов и согласованность сохранённых метрик."""
    frames = _frame_map(rows)
    if not frames:
        raise ValueError("Cannot analyze an empty test set")
    inventory = {}
    for frame_id, row in frames.items():
        objects = row["per_object"]
        ids = [int(obj["index"]) for obj in objects]
        if len(ids) != len(set(ids)) or any(index < 0 for index in ids):
            raise ValueError(f"Ground-truth object IDs must be unique and nonnegative: {frame_id}")
        if any(not math.isfinite(float(obj["depth"])) or float(obj["depth"]) <= 0 for obj in objects):
            raise ValueError(f"Ground-truth depths must be finite and positive: {frame_id}")
        if any(not isinstance(obj["detected"], (bool, np.bool_)) for obj in objects):
            raise ValueError(f"Detected flags must be boolean: {frame_id}")
        counts = {name: row[name] for name in ("N", "TP", "FP", "FN")}
        if any(not isinstance(value, (int, np.integer)) or isinstance(value, bool) or value < 0
               for value in counts.values()):
            raise ValueError(f"Detection counts must be nonnegative integers: {frame_id}")
        found = sum(bool(obj["detected"]) for obj in objects)
        if counts["N"] != len(objects) or counts["TP"] != found or counts["FN"] != len(objects) - found:
            raise ValueError(f"Detection counts disagree with per-object outcomes: {frame_id}")
        ranked = row["ranked"]
        if any((d["tp"], d["fp"]) not in ((1, 0), (0, 1))
               or not math.isfinite(float(d["score"])) or not 0 <= float(d["score"]) <= 1
               for d in ranked):
            raise ValueError(f"Invalid ranked detections: {frame_id}")
        if sum(d["tp"] for d in ranked) != found or sum(d["fp"] for d in ranked) != counts["FP"]:
            raise ValueError(f"Ranked detections disagree with frame counts: {frame_id}")
        if "ap_ranked" in row:
            ap_ranked = row["ap_ranked"]
            if (any((d["tp"], d["fp"]) not in ((1, 0), (0, 1))
                    or not 0.001 <= float(d["score"]) <= 1 for d in ap_ranked)
                    or not found <= sum(d["tp"] for d in ap_ranked) <= len(objects)):
                raise ValueError(f"Invalid low-threshold predictions for AP: {frame_id}")
        inventory[frame_id] = tuple(sorted((int(obj["index"]), float(obj["depth"])) for obj in objects))
    return inventory


def _aligned_counts(
    baseline_runs: Sequence[Sequence[dict[str, Any]]],
    proposed_runs: Sequence[Sequence[dict[str, Any]]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not baseline_runs or len(baseline_runs) != len(proposed_runs):
        raise ValueError("Provide equal, nonempty sets of paired training runs")
    frame_ids = sorted(_frame_map(baseline_runs[0]))
    if not frame_ids:
        raise ValueError("Cannot bootstrap an empty test set")
    baseline, proposed, totals = [], [], []
    reference_inventory = _frame_inventory(baseline_runs[0])
    for left_rows, right_rows in zip(baseline_runs, proposed_runs, strict=True):
        left, right = _frame_map(left_rows), _frame_map(right_rows)
        if sorted(left) != frame_ids or sorted(right) != frame_ids:
            raise ValueError("All methods and seeds must evaluate the same frames")
        if _frame_inventory(left_rows) != reference_inventory or _frame_inventory(right_rows) != reference_inventory:
            raise ValueError("Ground-truth objects or depths differ across methods or seeds")
        for frame_id in frame_ids:
            left_objects = {int(o["index"]) for o in left[frame_id]["per_object"]}
            right_objects = {int(o["index"]) for o in right[frame_id]["per_object"]}
            if left_objects != right_objects or left[frame_id]["N"] != right[frame_id]["N"]:
                raise ValueError(f"Ground-truth objects differ for frame {frame_id}")
        baseline.append([left[f]["TP"] for f in frame_ids])
        proposed.append([right[f]["TP"] for f in frame_ids])
        totals.append([left[f]["N"] for f in frame_ids])
    n = np.asarray(totals, dtype=np.int64)
    if not np.array_equal(n, np.broadcast_to(n[0], n.shape)):
        raise ValueError("Ground-truth counts must be identical across training seeds")
    if not n.sum():
        raise ValueError("The test set contains no evaluable objects")
    return np.asarray(baseline), np.asarray(proposed), n


def paired_bootstrap_recall(
    baseline_runs: Sequence[Sequence[dict[str, Any]]],
    proposed_runs: Sequence[Sequence[dict[str, Any]]],
    *,
    replicates: int = 1000,
    seed: int = 0,
    frame_groups: dict[str, str] | None = None,
) -> dict[str, float | int]:
    """Пересэмплирует группы совместно для сравниваемых моделей и seed."""
    baseline, proposed, n = _aligned_counts(baseline_runs, proposed_runs)
    groups, count = _group_index(sorted(_frame_map(baseline_runs[0])), frame_groups)
    draws = _cluster_draws(groups, count, replicates, seed)
    return _bootstrap_recall_counts(baseline, proposed, n, draws)


def _group_index(frame_ids: list[str], frame_groups: dict[str, str] | None) -> tuple[np.ndarray, int]:
    if frame_groups is None:
        return np.arange(len(frame_ids)), len(frame_ids)
    if set(frame_groups) != set(frame_ids) or any(not value for value in frame_groups.values()):
        raise ValueError("Resampling group map must cover exactly the expected test frames")
    lookup = {group: index for index, group in enumerate(sorted(set(frame_groups.values())))}
    return np.asarray([lookup[frame_groups[frame]] for frame in frame_ids]), len(lookup)


def _cluster_draws(groups: np.ndarray, count: int, replicates: int, seed: int) -> np.ndarray:
    if replicates < 1:
        raise ValueError("replicates must be positive")
    rng = np.random.default_rng(seed)
    return rng.multinomial(count, np.full(count, 1 / count), size=replicates)[:, groups]


def _bootstrap_recall_counts(baseline: np.ndarray, proposed: np.ndarray, n: np.ndarray, draws: np.ndarray) -> dict:
    total = n.sum(axis=1)
    left = baseline.sum(axis=1) / total
    right = proposed.sum(axis=1) / total
    sampled_n = draws @ n[0]
    valid = sampled_n > 0
    if not np.any(valid):
        raise ValueError("No bootstrap sample contained evaluable objects")
    distribution = (draws[valid] @ (proposed - baseline).T / sampled_n[valid, None]).mean(axis=1)
    lower, upper = np.quantile(distribution, [0.025, 0.975])
    return {
        "baseline_recall": float(left.mean()),
        "proposed_recall": float(right.mean()),
        "effect": float((right - left).mean()),
        "ci_lower": float(lower),
        "ci_upper": float(upper),
        "replicates": len(draws),
        "valid_replicates": len(distribution),
        "training_runs": len(baseline),
    }


def _null_signs(group_count: int, seed: int) -> tuple[np.ndarray, bool]:
    """Готовит перестановки знаков разностей на уровне поездок."""
    if group_count <= 15:
        bits = np.arange(2**group_count)[:, None] >> np.arange(group_count)
        return (2 * (bits & 1) - 1).astype(np.int8), True
    rng = np.random.default_rng(seed)
    return 2 * rng.integers(0, 2, size=(CLUSTER_RANDOMIZATIONS, group_count), dtype=np.int8) - 1, False


def _cluster_p_value(delta: np.ndarray, groups: np.ndarray, signs: np.ndarray, exhaustive: bool) -> float:
    net_gains = np.zeros(signs.shape[1], dtype=np.int64)
    np.add.at(net_gains, groups, delta)
    extreme = int(np.count_nonzero(np.abs(signs @ net_gains) >= abs(net_gains.sum())))
    return extreme / len(signs) if exhaustive else (1 + extreme) / (1 + len(signs))


def _ap_decision(lower: float, upper: float) -> str:
    if lower >= AP_MARGIN - 1e-12:
        return "noninferior"
    if upper < AP_MARGIN - 1e-12:
        return "inferior"
    return "inconclusive"


def _paired_ap(pairs: list[tuple[RankedAP, RankedAP]], draws: np.ndarray) -> dict:
    full = np.ones(draws.shape[1], dtype=np.int64)
    point = [right.compute(full) - left.compute(full) for left, right in pairs]
    valid_draws = draws[draws @ pairs[0][0].objects > 0]
    if not len(valid_draws):
        raise ValueError("No bootstrap sample contained evaluable objects for AP")
    distribution = [np.mean([right.compute(draw) - left.compute(draw) for left, right in pairs])
                    for draw in valid_draws]
    effect = float(np.mean(point))
    lower, upper = map(float, np.quantile(distribution, [0.025, 0.975]))
    return {"effect": effect, "ci_lower": lower, "ci_upper": upper, "margin": AP_MARGIN,
            "replicates": len(draws), "valid_replicates": len(valid_draws),
            "by_seed_effect": point, "status": _ap_decision(lower, upper)}


def exact_mcnemar(baseline_rows: Sequence[dict[str, Any]], proposed_rows: Sequence[dict[str, Any]]) -> dict[str, float | int]:
    """Считает точный двусторонний критерий Мак-Немара по объектам."""
    _aligned_counts([baseline_rows], [proposed_rows])
    left, right = _frame_map(baseline_rows), _frame_map(proposed_rows)
    lost = gained = both_found = both_missed = 0
    for frame_id in sorted(left):
        left_objects = {int(o["index"]): bool(o["detected"]) for o in left[frame_id]["per_object"]}
        right_objects = {int(o["index"]): bool(o["detected"]) for o in right[frame_id]["per_object"]}
        for object_id, found in left_objects.items():
            other = right_objects[object_id]
            lost += found and not other
            gained += not found and other
            both_found += found and other
            both_missed += not found and not other
    discordant = lost + gained
    p_value = float(binomtest(min(lost, gained), discordant, 0.5, alternative="two-sided").pvalue) if discordant else 1.0
    return {"lost": int(lost), "gained": int(gained), "both_found": int(both_found), "both_missed": int(both_missed), "p_value": p_value}


def holm_adjust(p_values: Sequence[float]) -> list[float]:
    """Применяет поправку Холма и возвращает p в исходном порядке."""
    values = np.asarray(p_values, dtype=np.float64)
    if np.any(~np.isfinite(values)) or np.any((values < 0) | (values > 1)):
        raise ValueError("P-values must be finite numbers in [0, 1]")
    order = np.argsort(values, kind="stable")
    adjusted = np.empty(len(values), dtype=np.float64)
    previous = 0.0
    for rank, index in enumerate(order):
        previous = max(previous, (len(values) - rank) * float(values[index]))
        adjusted[index] = min(1.0, previous)
    return adjusted.tolist()


def _recall_seed_summary(runs: list[dict[str, Any]]) -> dict[str, float | None]:
    values = [float(r["summary"]["recall"]) for r in runs if r["summary"]["recall"] is not None]
    return {"mean": float(np.mean(values)) if values else None, "std": float(np.std(values, ddof=1)) if len(values) > 1 else None}


def analyze_experiment(
    evaluations_dir: str | Path,
    output_dir: str | Path,
    *,
    bootstrap_replicates: int = 1000,
    seed: int = 0,
    expected_seeds: Sequence[int] = (0, 1, 2),
    allow_synthetic: bool = False,
    expected_frame_ids: Sequence[str] | None = None,
    expected_protocol_hash: str | None = None,
    expected_test_manifest_hash: str | None = None,
    frame_groups: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Собирает метрики и проверяет H1–H3 при экспозиции 20 мс."""
    expected_seeds = tuple(expected_seeds)
    if not expected_seeds or len(expected_seeds) != len(set(expected_seeds)) or not set(expected_seeds) <= {0, 1, 2}:
        raise ValueError("Expected seeds must be a unique nonempty subset of 0, 1, 2")
    expected_seeds = tuple(sorted(expected_seeds))
    if expected_frame_ids is not None and len(expected_frame_ids) != len(set(map(str, expected_frame_ids))):
        raise ValueError("Expected test frame IDs must be unique")
    required_conditions = {(0.0, 0.0)} | {(float(v), float(t)) for v in (15, 30, 45, 60, 90, 120) for t in (20, 33)}
    paths = sorted(Path(evaluations_dir).rglob("*.json"))
    records: dict[tuple[str, int, float, float], dict[str, Any]] = {}
    data_statuses, protocol_hashes, test_hashes = set(), set(), set()
    detector_identities: dict[tuple[str, int], str] = {}
    restoration_identities: set[tuple[str, str]] = set()
    reference_inventory = None
    for path in paths:
        with path.open(encoding="utf-8") as stream:
            record = json.load(stream)
        if not isinstance(record, dict) or not {"method", "seed", "speed_kmh", "exposure_ms", "frames"} <= record.keys():
            continue
        if float(record.get("iou_threshold", 0.5)) != 0.5:
            continue
        if record.get("status") == "resource_pilot":
            raise ValueError("Resource pilot evaluations cannot be used to test H1–H3")
        if record.get("status") not in {"research", "synthetic_smoke"}:
            raise ValueError(f"Missing or invalid research/synthetic status in {path}")
        if record["status"] == "synthetic_smoke" and not allow_synthetic:
            raise ValueError("Synthetic smoke evaluations cannot be analyzed as research; use allow_synthetic=True explicitly")
        if not record.get("protocol_hash") or not record.get("test_manifest_hash"):
            raise ValueError(f"Protocol and test-manifest hashes are required in {path}")
        if expected_protocol_hash is not None and record["protocol_hash"] != expected_protocol_hash:
            raise ValueError(f"Evaluation belongs to a different expected protocol: {path}")
        if expected_test_manifest_hash is not None and record["test_manifest_hash"] != expected_test_manifest_hash:
            raise ValueError(f"Evaluation belongs to a different expected test manifest: {path}")
        data_statuses.add(record["status"])
        protocol_hashes.add(str(record["protocol_hash"]))
        test_hashes.add(str(record["test_manifest_hash"]))
        key = (str(record["method"]), int(record["seed"]), float(record["speed_kmh"]), float(record["exposure_ms"]))
        if key[0] not in {"B0", "P1", "P2", "P3"} or key[1] not in expected_seeds:
            raise ValueError(f"Unapproved method or seed in {path}")
        if key[2:] not in required_conditions:
            raise ValueError(f"Noncanonical test condition in {path}; the common clean condition is (0, 0)")
        inventory = _frame_inventory(record["frames"])
        if expected_frame_ids is not None and set(inventory) != set(map(str, expected_frame_ids)):
            raise ValueError(f"Evaluation does not contain the expected test frames: {path}")
        if reference_inventory is not None and inventory != reference_inventory:
            raise ValueError(f"Ground-truth frames, object IDs or depths differ across evaluations: {path}")
        reference_inventory = inventory
        weights = record.get("weights_sha256")
        if weights:
            detector_key = ("B0" if key[0] == "P3" else key[0], key[1])
            if detector_key in detector_identities and detector_identities[detector_key] != weights:
                raise ValueError(f"Detector weights differ across conditions or B0/P3: {path}")
            detector_identities[detector_key] = str(weights)
        if key[0] == "P3":
            metadata = record.get("deblurring", {})
            restoration_weights = record.get("deblur_weights_sha256")
            restoration_source = metadata.get("model_file_sha256")
            if record["status"] == "research" and (not restoration_weights or not restoration_source):
                raise ValueError(f"P3 research evaluations require restoration weights and model-source hashes: {path}")
            if restoration_weights and restoration_source:
                if metadata.get("weights_sha256", restoration_weights) != restoration_weights:
                    raise ValueError(f"Inconsistent P3 restoration weights metadata: {path}")
                restoration_identities.add((str(restoration_weights), str(restoration_source)))
        if key in records:
            raise ValueError(f"Duplicate evaluation for {key}: {path}")
        record["frames"].sort(key=lambda row: str(row["frame_id"]))
        record["summary"] = summarize_frames(record["frames"])
        record["source_file"] = str(path.resolve())
        records[key] = record
    if len(data_statuses) > 1 or len(protocol_hashes) > 1 or len(test_hashes) > 1:
        raise ValueError("Cannot mix research/synthetic data, protocols, or test manifests in one analysis")
    if len(restoration_identities) > 1:
        raise ValueError("P3 restoration weights or model source differ across conditions or seeds")
    research = data_statuses == {"research"}
    if research and frame_groups is None:
        raise ValueError("Research analysis requires original test drive assignments")
    group_count = 0
    if reference_inventory:
        groups, group_count = _group_index(sorted(reference_inventory), frame_groups)
        if research and group_count < 2:
            raise ValueError("Research analysis requires more than one independent test drive")
        draws = _cluster_draws(groups, group_count, bootstrap_replicates, seed)
        signs, exhaustive = _null_signs(group_count, seed)

    def lookup(method: str, run_seed: int, speed: float, exposure: float) -> dict[str, Any] | None:
        exact = records.get((method, run_seed, speed, exposure))
        if exact is not None or speed != 0:
            return exact
        candidates = [r for (m, s, v, _), r in records.items() if m == method and s == run_seed and v == 0]
        if len(candidates) > 1:
            raise ValueError(f"Multiple ambiguous clean evaluations for {method}, seed {run_seed}")
        return candidates[0] if candidates else None

    comparisons = []
    missing = []
    conditions = [(0, 0)] + [(v, t) for v in (15, 30, 45, 60, 90, 120) for t in (20, 33)]
    for method in ("B0", "P1", "P2", "P3"):
        for speed, exposure in conditions:
            missing_seeds = [int(s) for s in expected_seeds if lookup(method, s, speed, exposure) is None]
            if missing_seeds:
                missing.append({"comparison": f"Условие {method}, v={speed}, t={exposure}", "missing_seeds": missing_seeds})
    definitions = [
        ("H1", "B0", 90, "B0", 0, 0.10),
        *[("H2", "B0", v, "P1", v, 0.05) for v in (60, 90, 120)],
        *[("H3_P2", "P2", v, "P1", v, 0.02) for v in (60, 90, 120)],
        *[("H3_P3", "P3", v, "P1", v, 0.0) for v in (60, 90, 120)],
    ]
    for hypothesis, left_method, left_speed, right_method, right_speed, threshold in definitions:
        paired = []
        missing_seeds = []
        for run_seed in expected_seeds:
            left = lookup(left_method, run_seed, left_speed, 20)
            right = lookup(right_method, run_seed, right_speed, 20)
            if left is None or right is None:
                missing_seeds.append(int(run_seed))
            else:
                paired.append((int(run_seed), left, right))
        label = f"{hypothesis}: {right_method}({right_speed}) - {left_method}({left_speed}), t=20"
        if missing_seeds:
            missing.append({"comparison": label, "missing_seeds": missing_seeds})
            continue
        baseline, proposed, n = _aligned_counts(
            [left["frames"] for _, left, _ in paired], [right["frames"] for _, _, right in paired]
        )
        boot = _bootstrap_recall_counts(baseline, proposed, n, draws)
        by_seed = []
        for index, (run_seed, left, right) in enumerate(paired):
            delta = proposed[index] - baseline[index]
            diagnostic = exact_mcnemar(left["frames"], right["frames"])
            by_seed.append({
                "seed": run_seed,
                "effect": float(delta.sum() / n[index].sum()),
                "cluster_p_value": _cluster_p_value(delta, groups, signs, exhaustive),
                "object_mcnemar": diagnostic,
            })
        comparisons.append({
            "hypothesis": hypothesis,
            "label": label,
            "speed_kmh": max(left_speed, right_speed),
            "exposure_ms": 20,
            "threshold": threshold,
            **boot,
            "by_seed": by_seed,
        })
    for family in ("H1", "H2", "H3_P2", "H3_P3"):
        members = [r for r in comparisons if r["hypothesis"] == family]
        for run_seed in expected_seeds:
            cells = [next(r for r in member["by_seed"] if r["seed"] == run_seed) for member in members]
            planned_count = 1 if family == "H1" else 3
            adjusted_values = holm_adjust([r["cluster_p_value"] for r in cells] + [1.0] * (planned_count - len(cells)))
            for cell, adjusted in zip(cells, adjusted_values[:len(cells)], strict=True):
                cell["p_holm"] = adjusted
        for member in members:
            member["meets_threshold"] = member["effect"] >= member["threshold"] - 1e-12 if family != "H3_P3" else member["effect"] > 0
            member["positive_ci"] = member["ci_lower"] > 0
            member["all_seeds_significant"] = all(r["effect"] > 0 and r["p_holm"] < 0.05 for r in member["by_seed"])
            member["status"] = "confirmed" if member["meets_threshold"] and member["positive_ci"] and member["all_seeds_significant"] else "not_confirmed"

    clean_ap = []
    for run_seed in expected_seeds:
        left, right = lookup("B0", run_seed, 0, 20), lookup("P1", run_seed, 0, 20)
        if left is None or right is None or left["summary"]["AP50"] is None:
            continue
        if research and any("ap_ranked" not in frame for record in (left, right) for frame in record["frames"]):
            raise ValueError("Clean AP noninferiority requires the original low-threshold ranked predictions")
        clean_ap.append((RankedAP(left["frames"]), RankedAP(right["frames"])))
    ap = _paired_ap(clean_ap, draws) if len(clean_ap) == len(expected_seeds) else None
    hypotheses = {}
    for name, families, required_count in [("H1", {"H1"}, 1), ("H2", {"H2"}, 3), ("H3", {"H3_P2", "H3_P3"}, 6)]:
        members = [r for r in comparisons if r["hypothesis"] in families]
        if len(members) != required_count or (name == "H2" and ap is None):
            status = "incomplete"
        elif not all(r["status"] == "confirmed" for r in members):
            status = "not_confirmed"
        elif name != "H2" or ap["status"] == "noninferior":
            status = "confirmed"
        else:
            status = "inconclusive" if ap["status"] == "inconclusive" else "not_confirmed"
        hypotheses[name] = {"status": status}
    hypotheses["H2"]["clean_AP50"] = ap

    if set(expected_seeds) != {0, 1, 2}:
        for hypothesis in hypotheses.values():
            hypothesis["status"] = "incomplete"
        for comparison in comparisons:
            comparison["status"] = "incomplete"

    synthetic_only = data_statuses == {"synthetic_smoke"}
    if synthetic_only:
        for hypothesis in hypotheses.values():
            hypothesis["status"] = "synthetic_only"
        for comparison in comparisons:
            comparison["status"] = "synthetic_only"

    grouped: dict[tuple[str, float, float], list[dict[str, Any]]] = {}
    for (method, _, speed, exposure), record in records.items():
        grouped.setdefault((method, speed, exposure), []).append(record)
    summary_rows = []
    for (method, speed, exposure), runs in sorted(grouped.items()):
        recall = _recall_seed_summary(runs)
        aps = [r["summary"]["AP50"] for r in runs if r["summary"]["AP50"] is not None]
        precisions = [r["summary"]["precision"] for r in runs]
        by_distance = {}
        for band in ("0-20", "20-40", "40+"):
            entries = [r["summary"]["by_distance"][band] for r in runs]
            values = [entry["recall"] for entry in entries if entry["recall"] is not None]
            by_distance[band] = {
                "N": entries[0]["N"],
                "recall_mean": float(np.mean(values)) if values else None,
                "recall_std": float(np.std(values, ddof=1)) if len(values) > 1 else None,
            }
        summary_rows.append({
            "method": method, "speed_kmh": speed, "exposure_ms": exposure,
            "seeds": sorted(int(r["seed"]) for r in runs),
            "recall_mean": recall["mean"], "recall_std": recall["std"],
            "AP50_mean": float(np.mean(aps)) if aps else None,
            "AP50_std": float(np.std(aps, ddof=1)) if len(aps) > 1 else None,
            "precision_mean": float(np.mean(precisions)),
            "precision_std": float(np.std(precisions, ddof=1)) if len(precisions) > 1 else None,
            "N": int(runs[0]["summary"]["N"]),
            "by_distance": by_distance,
            "latency": [r.get("latency") for r in runs if r.get("latency") is not None],
        })
    latency_rows = []
    latency_dir = Path(evaluations_dir).parent / "latency"
    if records and latency_dir.is_dir():
        for path in sorted(latency_dir.glob("*.json")):
            timing = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(timing, dict) or not {"method", "seed", "condition", "median_ms"} <= timing.keys():
                continue
            if timing.get("status") not in data_statuses or timing.get("protocol_hash") not in protocol_hashes or timing.get("test_manifest_hash") not in test_hashes:
                raise ValueError(f"Latency belongs to another or unidentified dataset/protocol: {path}")
            if timing["method"] == "P3" and restoration_identities:
                metadata = timing.get("deblurring", {})
                identity = (str(metadata.get("weights_sha256")), str(metadata.get("model_file_sha256")))
                if identity not in restoration_identities:
                    raise ValueError(f"P3 latency uses different or unidentified restoration weights/source: {path}")
            latency_rows.append(timing)
    analysis = {
        "schema_version": 2,
        "status": "complete" if records and not missing and not synthetic_only and list(expected_seeds) == [0, 1, 2] else "incomplete",
        "data_status": next(iter(data_statuses)) if data_statuses else None,
        "protocol_hash": next(iter(protocol_hashes)) if protocol_hashes else None,
        "test_manifest_hash": next(iter(test_hashes)) if test_hashes else None,
        "evaluation_count": len(records),
        "expected_seeds": list(expected_seeds),
        "bootstrap_replicates": bootstrap_replicates,
        "resampling_unit": ("original_drive" if research else
                            "synthetic_group" if frame_groups is not None else "synthetic_frame"),
        "resampling_groups": group_count,
        "cluster_test": {"method": "two-sided paired group sign flips",
                         "randomizations": len(signs) if group_count else 0,
                         "exhaustive": exhaustive if group_count else None},
        "hypotheses": hypotheses,
        "comparisons": comparisons,
        "missing": missing,
        "summary_rows": summary_rows,
        "latency_rows": latency_rows,
        "notes": [
            "Пороговые эффекты и гипотезы проверяются при экспозиции 20 мс; условия 33 мс представлены описательно.",
            "H2 и H3 должны выполняться отдельно при каждой скорости 60, 90 и 120 км/ч.",
            "В каждом seed поправка Холма отдельно охватывает H1 (один тест), H2 (три скорости), P1−P2 (три скорости) и P1−P3 (три скорости). Она применяется к двусторонним p перестановки знаков целых поездок.",
            "Парный бутстреп использует одинаковые выборки целых исходных поездок для всех сравнений, методов, условий и seed. В технической проверке используются указанные искусственные группы или кадры.",
            "Интервал бутстрепа условен на трёх обученных моделях и не охватывает всю вариативность обучения.",
            "Объектный Мак-Немар служит диагностикой. Подтверждение требует положительного эффекта и кластерной значимости в каждом seed, положительной нижней границы ДИ среднего эффекта и достижения практического порога точечной оценкой.",
            "Положительная нижняя граница ДИ для Recall не означает достижения практического порога всей доверительной областью.",
            "Для H2 на резких кадрах нижняя граница парного 95 % ДИ разности AP50 должна быть не ниже −1 п. п. AP50 заново считается по общему ранжированию с кратностью каждого выбранного кадра.",
            "Статистическая незначимость означает отсутствие достаточных оснований для подтверждения, а не доказательство отсутствия эффекта.",
            "Численные результаты отражают только переданные файлы оценивания; синтетический smoke-тест не является исследовательским экспериментом KITTI.",
        ],
    }
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    (output / "analysis.json").write_text(json.dumps(analysis, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return analysis
