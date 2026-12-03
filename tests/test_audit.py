"""Проверки согласованности данных и параметров эксперимента."""

from copy import deepcopy
import json

import numpy as np
import pytest
import yaml

from motion_blur.config import load_config
from motion_blur.pipeline import prepare, prepared_manifest
from motion_blur.smoke import create_fixture


def fixture_config(tmp_path):
    create_fixture(tmp_path)
    cfg = deepcopy(load_config())
    cfg["dataset"].update(root=str(tmp_path / "kitti"), train_ids=str(tmp_path / "train.txt"),
                          test_ids=str(tmp_path / "test.txt"), prepared=str(tmp_path / "prepared"),
                          strict_counts=False)
    cfg["experiment"].update(output=str(tmp_path / "run"), status="synthetic_smoke", seeds=[0])
    return cfg


@pytest.mark.parametrize("target", ["label", "yaml", "split", "pool", "pool_metadata"])
def test_modified_derived_training_input_is_rejected(tmp_path, target):
    cfg = fixture_config(tmp_path)
    manifest = prepare(cfg)
    prepared = tmp_path / "prepared"
    targets = {
        "label": prepared / "labels/train" / f"{manifest['ids']['train'][0]}.txt",
        "yaml": prepared / "data.yaml", "split": prepared / "splits/train.txt",
        "pool": prepared / "length_pool.npy", "pool_metadata": prepared / "length_pool.json",
    }
    path = targets[target]
    if target == "pool":
        values = np.load(path, allow_pickle=False)
        np.save(path, values + 1)
    else:
        path.write_bytes(path.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="Prepared file|length pool"):
        prepared_manifest(cfg)


def test_small_fixture_cannot_be_relabelled_as_research(tmp_path):
    cfg = fixture_config(tmp_path)
    prepare(cfg)
    cfg["experiment"]["status"] = "research"
    cfg["dataset"]["strict_counts"] = True
    with pytest.raises(ValueError, match="3712/3769"):
        prepared_manifest(cfg)


def test_prepared_data_cannot_silently_use_other_current_lists(tmp_path):
    cfg = fixture_config(tmp_path)
    prepare(cfg)
    path = tmp_path / "train.txt"
    path.write_text("\n".join(reversed(path.read_text().splitlines())) + "\n")
    with pytest.raises(ValueError, match="frame lists"):
        prepared_manifest(cfg)


def test_internal_validation_settings_must_match_preparation(tmp_path):
    cfg = fixture_config(tmp_path)
    prepare(cfg)
    cfg["dataset"]["validation_fraction"] = 0.2
    with pytest.raises(ValueError, match="validation split"):
        prepared_manifest(cfg)


def test_repointing_a_prepared_image_is_detected(tmp_path):
    cfg = fixture_config(tmp_path)
    manifest = prepare(cfg)
    first, second = manifest["ids"]["train"][:2]
    image = tmp_path / "prepared/images/train" / f"{first}.png"
    image.unlink()
    try:
        image.symlink_to(tmp_path / "kitti/training/image_2" / f"{second}.png")
    except OSError as exc:
        pytest.skip(f"Среда запрещает создание символьных ссылок: {exc}")
    with pytest.raises(ValueError, match="Prepared image"):
        prepared_manifest(cfg)


@pytest.mark.parametrize("section,key,value", [
    ("training", "fraction", 0.1),
    ("evaluation", "bootstrap_replicates", 10),
    ("benchmark", "warmup", 1),
    ("benchmark", "repeats", 1),
])
def test_research_configuration_cannot_override_unchecked_scientific_settings(tmp_path, section, key, value):
    cfg = load_config()
    cfg.pop("_config_path")
    cfg[section][key] = value
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        load_config(config_path)


def test_generated_manifest_records_derived_training_files(tmp_path):
    cfg = fixture_config(tmp_path)
    manifest = prepare(cfg)
    saved = json.loads((tmp_path / "prepared/manifest.json").read_text())
    assert saved["prepared_files"] == manifest["prepared_files"]
    assert {"data.yaml", "splits/train.txt", "splits/val.txt", "splits/test.txt"} <= saved["prepared_files"].keys()
    assert set(saved["length_pool_sha256"]) == {"npy", "json"}
    assert prepared_manifest(cfg)["dataset_sha256"] == manifest["dataset_sha256"]


def test_full_experiment_measures_baseline_spread_before_alternative_training(monkeypatch):
    from motion_blur import pipeline

    cfg = load_config()
    calls = []
    monkeypatch.setattr(pipeline, "doctor", lambda _: {"full_experiment_ready": True})
    monkeypatch.setattr(pipeline, "prepare", lambda _: calls.append("prepare"))
    monkeypatch.setattr(pipeline, "generate_conditions", lambda _: calls.append("conditions"))
    monkeypatch.setattr(pipeline, "train", lambda _, methods, seeds: calls.append(("train", tuple(methods))))
    monkeypatch.setattr(pipeline, "evaluate", lambda _, methods, seeds: calls.append(("evaluate", tuple(methods))))
    monkeypatch.setattr(pipeline, "baseline_spread", lambda _: calls.append("baseline_spread"))
    monkeypatch.setattr(pipeline, "benchmark", lambda *_: None)
    monkeypatch.setattr(pipeline, "analyze", lambda _: {"status": "complete"})
    assert pipeline.run_experiment(cfg)["status"] == "complete"
    assert calls.index(("evaluate", ("B0",))) < calls.index("baseline_spread")
    assert calls.index("baseline_spread") < calls.index(("train", ("P1", "P2")))


@pytest.mark.parametrize("accelerated", [True, False])
def test_full_run_readiness_accepts_available_accelerator_and_keeps_cpu_technical(tmp_path, monkeypatch, accelerated):
    import torch
    from motion_blur import pipeline

    cfg = load_config()
    for field in ("root", "train_ids", "test_ids"):
        cfg["dataset"][field] = str(tmp_path)
    for field in ("repository", "weights"):
        cfg["deblurring"][field] = str(tmp_path)
    monkeypatch.setattr(pipeline, "environment", lambda: {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: accelerated)
    check = pipeline.doctor(cfg)
    assert check["resolved_device"] == ("mps" if accelerated else "cpu")
    assert check["full_experiment_ready"] is accelerated
    assert check["accelerator_available"] is accelerated


def test_research_timing_never_silently_substitutes_cpu(monkeypatch):
    from motion_blur import pipeline

    cfg = load_config()
    cfg["training"]["device"] = cfg["evaluation"]["device"] = "cpu"
    monkeypatch.setattr(pipeline, "prepared_manifest", lambda _: {})
    monkeypatch.setattr(pipeline, "validate_condition", lambda *args, **kwargs: {})
    with pytest.raises(ValueError, match="Research latency requires"):
        pipeline.benchmark(cfg, "B0", 0)


def test_baseline_spread_is_recorded_without_changing_thresholds(tmp_path):
    from motion_blur.config import protocol_hash, write_json
    from motion_blur.pipeline import baseline_spread

    cfg = fixture_config(tmp_path)
    cfg["experiment"]["seeds"] = [0, 1, 2]
    manifest = prepare(cfg)
    for condition in ["clean", "v90_t20"]:
        for seed, recall in enumerate([0.7, 0.8, 0.9]):
            record = {"protocol_hash": protocol_hash(cfg), "test_manifest_hash": manifest["dataset_sha256"],
                      "frames": [{"frame_id": key} for key in manifest["ids"]["test"]],
                      "summary": {"recall": recall, "AP50": recall}}
            write_json(tmp_path / "run/evaluations/B0" / f"seed{seed}" / condition / "metrics_iou0.5.json", record)
    result = baseline_spread(cfg)
    assert result["conditions"][0]["metrics"]["recall"]["std"] == pytest.approx(0.1)
    assert result["thresholds_changed"] is False
    assert (tmp_path / "run/baseline_spread.json").exists()
