"""Сквозная техническая проверка на искусственных кадрах."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np

from .config import write_json


def create_fixture(directory: Path) -> None:
    from .data import save_image

    root = directory / "kitti" / "training"
    for name in ("image_2", "label_2", "calib"):
        (root / name).mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(123)
    ids = [f"{index:06d}" for index in range(22)]
    for index, key in enumerate(ids):
        image = np.full((96, 160, 3), (105, 130, 150), dtype=np.uint8)
        image[60:] = (65, 65, 65)
        x, y = 12 + index % 6 * 18, 30
        image[y:y + 36, x:x + 32] = (190, 55 + index % 3 * 30, 35)
        image[y + 4:y + 14, x + 4:x + 28] = (65, 95, 120)
        image[y + 30:y + 39, x + 3:x + 9] = 15
        image[y + 30:y + 39, x + 23:x + 29] = 15
        noise = rng.integers(-3, 4, size=image.shape, dtype=np.int16)
        image = np.clip(image.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        save_image(root / "image_2" / f"{key}.png", image)
        depth = 8 + index % 3 * 8
        line = f"Car 0 0 0 {x} {y} {x + 32} {y + 39} 1.5 1.6 4.2 0 0 {depth} 0\n"
        (root / "label_2" / f"{key}.txt").write_text(line)
        (root / "calib" / f"{key}.txt").write_text("P2: 160 0 80 0 0 160 48 0 0 0 1 0\n")
    (directory / "train.txt").write_text("\n".join(ids[:16]) + "\n")
    (directory / "test.txt").write_text("\n".join(ids[16:]) + "\n")


def run_smoke(config: dict, directory: Path, *, train_models: bool = False, input_dir: Path | None = None) -> dict:
    from .pipeline import evaluate, generate_conditions, prepare, train
    from .data import load_image, read_labels
    from .metrics import evaluate_frame, summarize_frames

    directory = directory.resolve()
    source = input_dir.resolve() if input_dir is not None else directory
    if input_dir is None:
        create_fixture(source)
    cfg = deepcopy(config)
    cfg["dataset"].update(root=str(source / "kitti"), train_ids=str(source / "train.txt"),
                          test_ids=str(source / "test.txt"), prepared=str(directory / "prepared"),
                          strict_counts=False)
    cfg["experiment"].update(output=str(directory / "run"), status="synthetic_smoke", seeds=[0],
                             speeds_kmh=[0, 90], exposures_ms=[20, 33])
    cfg["training"].update(model="yolov8n.yaml", pretrained=False, epochs=1, imgsz=128, batch=2,
                           close_mosaic=0, warmup_epochs=0.0, device="cpu", workers=0)
    cfg["evaluation"]["device"] = "cpu"
    manifest = prepare(cfg)
    generated = generate_conditions(cfg)
    key = manifest["ids"]["test"][0]
    objects = read_labels(source / "kitti" / "training" / "label_2" / f"{key}.txt")
    boxes = np.asarray([objects[0].bbox])
    checked = evaluate_frame(objects, boxes, np.array([0.9]))
    checked["frame_id"] = key
    summary = summarize_frames([checked])
    image = load_image(generated[1] / f"{key}.png")
    assert image.shape == (96, 160, 3)
    assert summary["recall"] == 1.0
    checks = ["KITTI parsing", "disjoint train/val/test", "training-only length pool",
              "three deterministic test conditions", "matching and aggregate recall"]
    if train_models:
        train(cfg, ["B0", "P1", "P2"], [0])
        outputs = evaluate(cfg, ["B0", "P1", "P2"], [0])
        checks.append(f"one-epoch CPU training of B0/P1/P2 and {len(outputs)} evaluation files")
    result = {
        "status": "synthetic_smoke", "checks": checks, "fixture_counts": manifest["counts"],
        "scientific_result": False,
        "note": "Technical validation only: artificial images, random YOLOv8n initialization, one seed/epoch. "
                "This does not test H1/H2/H3 and is not a KITTI result.",
    }
    write_json(directory / "smoke_result.json", result)
    return result
