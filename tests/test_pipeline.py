"""Проверки этапов эксперимента и связей между ними."""

from copy import deepcopy
import json
from pathlib import Path
import shutil

import numpy as np
import pytest

from motion_blur.config import condition_name, conditions, load_config, protocol_hash, write_json
from motion_blur.data import load_image, save_image
from motion_blur.metrics import evaluate_frame
from motion_blur.pipeline import (
    benchmark, evaluate, generate_conditions, prepare, prepared_manifest, selected_conditions,
    validate_condition, validate_selection,
)
from motion_blur.smoke import create_fixture
from motion_blur.statistics import analyze_experiment


@pytest.fixture
def prepared_fixture(tmp_path):
    create_fixture(tmp_path)
    cfg = load_config()
    cfg["dataset"].update(root=str(tmp_path / "kitti"), train_ids=str(tmp_path / "train.txt"), test_ids=str(tmp_path / "test.txt"), prepared=str(tmp_path / "prepared"), strict_counts=False)
    cfg["experiment"].update(output=str(tmp_path / "run"), status="synthetic_smoke", seeds=[0], speeds_kmh=[0, 90], exposures_ms=[20, 33])
    manifest = prepare(cfg)
    return cfg, manifest


def test_approved_grid_has_thirteen_conditions_and_one_shared_clean_case():
    cfg = load_config()
    grid = conditions(cfg)
    assert len(grid) == len(set(grid)) == 13
    assert [item for item in grid if item[0] == 0] == [(0, 0)]
    assert {condition_name(*item) for item in grid} == {"clean"} | {f"v{speed}_t{exposure}" for speed in [15, 30, 45, 60, 90, 120] for exposure in [20, 33]}
    assert selected_conditions(cfg, ["clean", "v90_t20"]) == [(0, 0), (90, 20)]
    with pytest.raises(ValueError, match="Unknown conditions"):
        selected_conditions(cfg, ["v90_t25"])


def test_protocol_identity_ignores_locations_but_changes_for_scientific_settings():
    original = load_config()
    moved = deepcopy(original)
    moved["dataset"].update(root="elsewhere", prepared="prepared_elsewhere", train_ids="train_elsewhere", test_ids="test_elsewhere")
    moved["experiment"]["output"] = "new_output"
    moved["training"].update(device="cpu", workers=2)
    moved["evaluation"]["device"] = "cpu"
    assert protocol_hash(original) == protocol_hash(moved)
    changed = deepcopy(original)
    changed["training"]["epochs"] = 49
    assert protocol_hash(original) != protocol_hash(changed)


def test_generated_cache_is_repeatable_and_shared_by_all_models(prepared_fixture):
    cfg, manifest = prepared_fixture
    generated = generate_conditions(cfg, ["clean", "v90_t20"])
    assert generated == generate_conditions(cfg, ["clean", "v90_t20"])
    for directory in generated:
        cache = json.loads((directory / "manifest.json").read_text())
        assert cache["frame_ids"] == manifest["ids"]["test"]
        assert set(cache["image_sha256"]) == set(manifest["ids"]["test"])
        assert cache["status"] == "synthetic_smoke"
    key = manifest["ids"]["test"][0]
    cached = generated[0] / f"{key}.png"
    original = Path(manifest["source_root"]) / "image_2" / cached.name
    assert cached.read_bytes() == original.read_bytes()


def test_clean_images_are_copied_when_symlinks_are_forbidden(request, monkeypatch):
    def forbid_symlink(*args, **kwargs):
        raise PermissionError("symlink permission denied")

    monkeypatch.setattr(Path, "symlink_to", forbid_symlink)
    cfg, manifest = request.getfixturevalue("prepared_fixture")
    images = Path(cfg["dataset"]["prepared"]) / "images"
    prepared_images = list(images.rglob("*.png"))
    assert len(prepared_images) == sum(len(ids) for ids in manifest["ids"].values())
    assert all(not file.is_symlink() for file in prepared_images)
    [directory] = generate_conditions(cfg, ["clean"])
    for frame in manifest["ids"]["test"]:
        copied = directory / f"{frame}.png"
        original = Path(manifest["source_root"]) / "image_2" / copied.name
        assert not copied.is_symlink()
        assert copied.read_bytes() == original.read_bytes()
    assert generate_conditions(cfg, ["clean"]) == [directory]


def test_corrupted_cached_image_is_rejected(prepared_fixture):
    cfg, manifest = prepared_fixture
    directory = generate_conditions(cfg, ["v90_t20"])[0]
    image_file = directory / f"{manifest['ids']['test'][0]}.png"
    image = load_image(image_file)
    image[0, 0] = 255 - image[0, 0]
    save_image(image_file, image)
    with pytest.raises(ValueError, match="modified condition cache"):
        generate_conditions(cfg, ["v90_t20"])


@pytest.mark.parametrize("tamper", ["missing_checksum", "empty_checksums", "frame_ids"])
def test_incomplete_cache_manifest_cannot_pass_vacuous_checksum_check(prepared_fixture, tamper):
    cfg, manifest = prepared_fixture
    directory = generate_conditions(cfg, ["v90_t20"])[0]
    marker = directory / "manifest.json"
    cache = json.loads(marker.read_text())
    if tamper == "missing_checksum":
        cache["image_sha256"].pop(manifest["ids"]["test"][0])
    elif tamper == "empty_checksums":
        cache["image_sha256"] = {}
    else:
        cache["frame_ids"] = []
    write_json(marker, cache)
    with pytest.raises(ValueError):
        generate_conditions(cfg, ["v90_t20"])


def test_changed_protocol_cannot_reuse_a_condition(prepared_fixture):
    cfg, _ = prepared_fixture
    generate_conditions(cfg, ["v90_t20"])
    changed = deepcopy(cfg)
    changed["experiment"]["corruption_seed"] += 1
    with pytest.raises(ValueError, match="Stale condition cache"):
        generate_conditions(changed, ["v90_t20"])


def test_modified_source_labels_invalidate_prepared_dataset(prepared_fixture):
    cfg, manifest = prepared_fixture
    label = Path(manifest["source_root"]) / "label_2" / f"{manifest['ids']['test'][0]}.txt"
    label.write_text(label.read_text() + "\n")
    with pytest.raises(ValueError, match="Source changed"):
        prepared_manifest(cfg)


def test_partial_synthetic_evaluation_never_confirms_scientific_hypotheses(prepared_fixture, tmp_path):
    cfg, manifest = prepared_fixture
    from motion_blur.data import KittiObject
    obj = KittiObject(0, "Car", 0.0, 0, (0, 0, 30, 30), 10.0)
    row = evaluate_frame([obj], np.array([[0, 0, 30, 30]]), np.array([0.9]))
    row["frame_id"] = manifest["ids"]["test"][0]
    record = {"method": "B0", "seed": 0, "speed_kmh": 0, "exposure_ms": 0, "frames": [row], "status": "synthetic_smoke", "protocol_hash": protocol_hash(cfg), "test_manifest_hash": manifest["dataset_sha256"]}
    evaluations = tmp_path / "evaluations"
    write_json(evaluations / "B0.json", record)
    with pytest.raises(ValueError, match="Synthetic"):
        analyze_experiment(evaluations, tmp_path / "rejected")
    analyzed = analyze_experiment(evaluations, tmp_path / "analysis", allow_synthetic=True, bootstrap_replicates=10)
    assert analyzed["status"] == "incomplete"
    assert analyzed["summary_rows"][0]["recall_mean"] == 1.0
    assert all(item["status"] == "synthetic_only" for item in analyzed["hypotheses"].values())


@pytest.mark.parametrize("target", ["v60_t20", "v90_t33"])
@pytest.mark.parametrize("stage", ["generate", "evaluate", "benchmark"])
def test_renamed_condition_cannot_be_evaluated_or_timed(prepared_fixture, monkeypatch, target, stage):
    cfg, _ = prepared_fixture
    cfg["experiment"]["speeds_kmh"] = [0, 60, 90]
    directory = generate_conditions(cfg, ["v90_t20"])[0]
    shutil.copytree(directory, directory.parent / target)
    from motion_blur import inference, pipeline
    monkeypatch.setattr(pipeline, "checkpoint", lambda *args: Path("unused.pt"))
    monkeypatch.setattr(inference, "Detector", lambda *args, **kwargs: None)
    with pytest.raises(ValueError, match="Stale condition cache"):
        if stage == "generate":
            generate_conditions(cfg, [target])
        elif stage == "evaluate":
            evaluate(cfg, ["B0"], [0], [target])
        else:
            benchmark(cfg, "B0", 0, target)


@pytest.mark.parametrize("field,value", [("status", "research"), ("corruption_seed", -1)])
def test_condition_rejects_changed_status_or_seed(prepared_fixture, field, value):
    cfg, manifest = prepared_fixture
    directory = generate_conditions(cfg, ["v90_t20"])[0]
    path = directory / "manifest.json"
    cache = json.loads(path.read_text())
    cache[field] = value
    write_json(path, cache)
    with pytest.raises(ValueError, match="Stale condition cache"):
        validate_condition(cfg, manifest, 90, 20)


@pytest.mark.parametrize("methods,seeds,training", [
    ([], [0], False), (["B0", "B0"], [0], False), (["unknown"], [0], False),
    (["P3"], [0], True), (["B0"], [], False), (["B0"], [0, 0], False),
    (["B0"], [3], False), (["B0"], [-1], False), (["B0"], [True], False),
])
def test_research_run_selection_rejects_invalid_or_duplicate_entries(methods, seeds, training):
    with pytest.raises(ValueError):
        validate_selection(load_config(), methods, seeds, training=training)


def test_research_run_selection_accepts_valid_subsets():
    cfg = load_config()
    validate_selection(cfg, ["B0", "P1", "P2"], [0, 1, 2], training=True)
    validate_selection(cfg, ["P3"], [2])
