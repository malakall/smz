import json
from pathlib import Path

import numpy as np
from PIL import Image
import pytest
import yaml

from motion_blur.data import (
    frame_seed, prepare_dataset, read_focal, read_ids, read_labels, validate_sources,
)


def _label(kind="Car", *, truncation=0, occlusion=0, top=5, bottom=35, depth=10):
    return f"{kind} {truncation} {occlusion} 0 2 {top} 32 {bottom} 1.5 1.8 4.2 0 1 {depth} 0\n"


def test_kitti_truncated_vehicle_behind_camera_retains_its_ignore_box(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text(_label("Truck", truncation=1.0, depth=-0.16) + _label(depth=19.08))
    truck, car = read_labels(path)
    assert truck.is_vehicle and truck.ignored and not truck.has_blur_depth
    assert truck.bbox == (2, 5, 32, 35)
    assert car.evaluable and car.has_blur_depth
    path.write_text(_label(depth=0))
    with pytest.raises(ValueError, match="evaluable vehicle depth"):
        read_labels(path)


def _dataset(tmp_path: Path, count=6):
    root = tmp_path / "kitti" / "training"
    for folder in ("image_2", "label_2", "calib"):
        (root / folder).mkdir(parents=True)
    for number in range(count):
        frame_id = f"{number:06d}"
        Image.fromarray(np.zeros((40, 60, 3), dtype=np.uint8)).save(root / "image_2" / f"{frame_id}.png")
        (root / "label_2" / f"{frame_id}.txt").write_text(_label() + _label(occlusion=2), encoding="utf-8")
        (root / "calib" / f"{frame_id}.txt").write_text("P2: 721 0 30 0 0 721 20 0 0 0 1 0\n", encoding="utf-8")
    train, test = tmp_path / "train.txt", tmp_path / "test.txt"
    train.write_text("000000\n000001\n000002\n000003\n", encoding="utf-8")
    test.write_text("000004\n000005\n", encoding="utf-8")
    return root.parent, train, test


def test_kitti_column_mapping_and_evaluation_filter(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text(
        _label(depth=17) + _label("Van", occlusion=1, truncation=.3)
        + _label("Truck", occlusion=2) + _label(bottom=29)
        + _label("DontCare", truncation=-1, occlusion=-1, depth=-1)
        + _label("Pedestrian"), encoding="utf-8",
    )
    labels = read_labels(path)
    assert labels[0].depth == 17
    assert labels[0].bbox == (2, 5, 32, 35)
    assert [label.evaluable for label in labels] == [True, True, False, False, False, False]
    assert [label.ignored for label in labels] == [False, False, True, True, True, False]


def test_invalid_vehicle_depth_fails_loudly(tmp_path):
    path = tmp_path / "labels.txt"
    path.write_text(_label(depth=0), encoding="utf-8")
    with pytest.raises(ValueError, match="depth"):
        read_labels(path)


def test_calibration_selects_p2_not_p0(tmp_path):
    path = tmp_path / "calib.txt"
    path.write_text("P0: 123 0 1 0 0 123 2 0 0 0 1 0\nP2: 721 0 1 0 0 721 2 0 0 0 1 0\n", encoding="utf-8")
    assert read_focal(path) == 721


def test_invalid_splits_are_rejected(tmp_path):
    path = tmp_path / "split.txt"
    path.write_text("000001\n000001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        read_ids(path)
    path.write_text("1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="six digits"):
        read_ids(path)


def test_fixed_splits_do_not_leak_and_keep_ignored_vehicles_as_train_positives(tmp_path):
    root, train, test = _dataset(tmp_path)
    output = tmp_path / "prepared"
    manifest = prepare_dataset(root, train, test, output, val_fraction=.25, expected_counts=False)
    ids = manifest["ids"]
    assert len(ids["train"]) == 3 and len(ids["val"]) == 1 and len(ids["test"]) == 2
    assert not (set(ids["train"]) & set(ids["val"]) or set(ids["train"]) & set(ids["test"]))
    assert set(ids["train"]) | set(ids["val"]) == {"000000", "000001", "000002", "000003"}
    yolo_lines = (output / "labels" / "train" / f"{ids['train'][0]}.txt").read_text().splitlines()
    assert len(yolo_lines) == 2
    assert all(line.startswith("0 ") for line in yolo_lines)
    assert yaml.safe_load((output / "data.yaml").read_text())["names"] == {0: "vehicle"}
    repeated = prepare_dataset(root, train, test, output, val_fraction=.25, expected_counts=False)
    assert repeated["dataset_sha256"] == manifest["dataset_sha256"]
    assert json.loads((output / "manifest.json").read_text())["ids"] == ids


def test_research_counts_and_overlap_are_enforced(tmp_path):
    root, train, test = _dataset(tmp_path)
    with pytest.raises(ValueError, match="3712"):
        prepare_dataset(root, train, test, tmp_path / "prepared")
    test.write_text("000001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="overlap"):
        prepare_dataset(root, train, test, tmp_path / "prepared", expected_counts=False)


def test_changed_source_pixels_invalidate_prepared_provenance(tmp_path):
    root, train, test = _dataset(tmp_path)
    manifest = prepare_dataset(root, train, test, tmp_path / "prepared", expected_counts=False)
    validate_sources(manifest)
    pixels = np.full((40, 60, 3), 10, dtype=np.uint8)
    Image.fromarray(pixels).save(root / "training" / "image_2" / "000000.png")
    with pytest.raises(ValueError, match="Source changed"):
        validate_sources(manifest)
    other = prepare_dataset(root, train, test, tmp_path / "new_prepared", expected_counts=False)
    assert other["dataset_sha256"] != manifest["dataset_sha256"]


def test_frame_seed_is_stable_and_distinguishes_condition_seeds():
    assert frame_seed(0, "000001") == frame_seed(0, "000001")
    assert len({frame_seed(0, "000001"), frame_seed(1, "000001"), frame_seed(0, "000002")}) == 3
