"""Загрузка и проверка настроек эксперимента."""

from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "experiment.yaml"


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    path = Path(path).resolve()
    with path.open(encoding="utf-8") as stream:
        config = yaml.safe_load(stream)
    if not isinstance(config, dict):
        raise ValueError("Configuration must be a YAML mapping")
    if config["experiment"]["augmentation_probability"] != 0.5:
        raise ValueError("The approved protocol fixes augmentation probability at 0.5")
    if config["experiment"]["status"] not in {"research", "synthetic_smoke", "resource_pilot"}:
        raise ValueError("Unknown experiment status")
    if config["experiment"]["status"] == "research":
        if not config["dataset"]["strict_counts"]:
            raise ValueError("Research runs require the full 3712/3769 split")
        if config["experiment"]["seeds"] != [0, 1, 2]:
            raise ValueError("Research runs require seeds 0, 1, 2")
        if config["training"]["model"] != "yolov8s.pt":
            raise ValueError("Research protocol specifies COCO-pretrained yolov8s.pt")
        expected = {
            "imgsz": 640, "batch": 16, "epochs": 50, "patience": 10, "optimizer": "SGD",
            "lr0": 0.01, "lrf": 0.01, "momentum": 0.937, "weight_decay": 0.0005,
            "warmup_epochs": 3.0, "hsv_h": 0.015, "hsv_s": 0.7, "hsv_v": 0.4,
            "translate": 0.1, "scale": 0.5, "fliplr": 0.5, "mosaic": 1.0, "close_mosaic": 10,
        }
        if any(config["training"].get(key) != value for key, value in expected.items()):
            raise ValueError("Research training settings must match the approved protocol")
        allowed_training = set(expected) | {"model", "device", "workers", "amp"}
        if set(config["training"]) - allowed_training:
            raise ValueError("Unapproved training overrides in research configuration")
        if config["training"]["workers"] != 0 or config["training"]["amp"] is not False:
            raise ValueError("Research implementation uses workers=0 and FP32 training")
        if (config["experiment"]["speeds_kmh"] != [0, 15, 30, 45, 60, 90, 120]
                or config["experiment"]["exposures_ms"] != [20, 33]):
            raise ValueError("Research runs require all 13 approved test conditions")
        if config["dataset"]["validation_fraction"] != 0.1 or config["dataset"]["split_seed"] != 0:
            raise ValueError("Research validation split must be fixed at 10%, seed 0")
        if (config["evaluation"]["confidence"] != 0.25 or config["evaluation"]["ap_confidence"] != 0.001
                or config["evaluation"]["nms_iou"] != 0.7
                or config["evaluation"]["iou_thresholds"] != [0.5, 0.7]):
            raise ValueError("Research metric thresholds must match the approved protocol")
        if config["evaluation"]["bootstrap_replicates"] != 1000:
            raise ValueError("The approved statistical protocol requires 1000 bootstrap replicates")
        if config["benchmark"]["warmup"] != 10 or config["benchmark"]["repeats"] != 5:
            raise ValueError("The approved timing protocol requires 10 warmup calls and 5 full passes")
        for key, canonical in (("train_ids", "chen_train.txt"), ("test_ids", "chen_test.txt")):
            selected = Path(config["dataset"][key])
            reference = PROJECT_ROOT / "splits" / canonical
            if selected.is_file() and reference.is_file():
                actual_ids = selected.read_text().split()
                if len(actual_ids) != len(set(actual_ids)) or set(actual_ids) != set(reference.read_text().split()):
                    raise ValueError("Research frame lists must match the fixed Chen split")
    config["_config_path"] = str(path)
    return config


def protocol_hash(config: dict) -> str:
    """Хеш протокола без путей и параметров устройства."""
    payload = deepcopy(config)
    payload.pop("_config_path", None)
    for key in ("root", "train_ids", "test_ids", "prepared"):
        payload["dataset"].pop(key, None)
    payload["experiment"].pop("output", None)
    payload["training"].pop("device", None)
    payload["training"].pop("workers", None)
    payload["evaluation"].pop("device", None)
    payload.pop("deblurring", None)
    sources = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        sources.update(source.name.encode())
        sources.update(source.read_bytes())
    payload["implementation_sha256"] = sources.hexdigest()
    return hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).hexdigest()


def conditions(config: dict) -> list[tuple[int, int]]:
    return [(0, 0)] + [
        (speed, exposure)
        for exposure in config["experiment"]["exposures_ms"]
        for speed in config["experiment"]["speeds_kmh"]
        if speed != 0
    ]


def condition_name(speed: float, exposure: float) -> str:
    return "clean" if speed == 0 else f"v{speed:g}_t{exposure:g}"


def write_json(path: Path, value: dict | list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    temporary.replace(path)
