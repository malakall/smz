"""Чтение разметки KITTI и подготовка данных для YOLO."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import shutil
from typing import Sequence

import numpy as np
from PIL import Image
import yaml

VEHICLE_CLASSES = frozenset({"Car", "Van", "Truck"})
IGNORE_CLASSES = frozenset({"DontCare", "Misc", "Tram"})


@dataclass(frozen=True)
class KittiObject:
    index: int
    kind: str
    truncation: float
    occlusion: int
    bbox: tuple[float, float, float, float]
    depth: float

    @property
    def is_vehicle(self) -> bool:
        return self.kind in VEHICLE_CLASSES

    @property
    def has_blur_depth(self) -> bool:
        return self.is_vehicle and self.depth > 0

    @property
    def evaluable(self) -> bool:
        return (
            self.is_vehicle
            and self.occlusion in (0, 1)
            and self.truncation <= 0.3
            and self.bbox[3] - self.bbox[1] >= 25.0
        )

    @property
    def ignored(self) -> bool:
        return (self.is_vehicle and not self.evaluable) or self.kind in IGNORE_CLASSES


def read_labels(path: str | Path) -> list[KittiObject]:
    """Читает разметку KITTI. Номер строки служит ID объекта внутри кадра."""
    path = Path(path)
    objects: list[KittiObject] = []
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines()):
        if not line.strip():
            continue
        fields = line.split()
        if len(fields) < 15:
            raise ValueError(f"{path}:{line_number + 1}: expected at least 15 KITTI fields")
        try:
            kind = fields[0]
            truncation = float(fields[1])
            occlusion = int(fields[2])
            bbox = tuple(float(value) for value in fields[4:8])
            depth = float(fields[13])
        except ValueError as exc:
            raise ValueError(f"{path}:{line_number + 1}: invalid numeric KITTI field") from exc
        if not all(math.isfinite(value) for value in (*bbox, truncation, depth)):
            raise ValueError(f"{path}:{line_number + 1}: non-finite annotation")
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"{path}:{line_number + 1}: bounding box has no area")
        obj = KittiObject(line_number, kind, truncation, occlusion, bbox, depth)
        if obj.evaluable and not obj.has_blur_depth:
            raise ValueError(f"{path}:{line_number + 1}: evaluable vehicle depth must be positive")
        objects.append(obj)
    return objects


def read_focal(path: str | Path) -> float:
    """Берёт фокусное расстояние цветной камеры из матрицы P2."""
    path = Path(path)
    for line in path.read_text(encoding="utf-8").splitlines():
        key, separator, values = line.partition(":")
        if separator and key.strip() == "P2":
            numbers = [float(value) for value in values.split()]
            if len(numbers) != 12 or not all(math.isfinite(v) for v in numbers):
                raise ValueError(f"{path}: P2 must contain twelve finite values")
            if numbers[0] <= 0:
                raise ValueError(f"{path}: focal length must be positive")
            return numbers[0]
    raise ValueError(f"{path}: calibration P2 is missing")


def read_ids(path: str | Path) -> list[str]:
    path = Path(path)
    ids = [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not ids:
        raise ValueError(f"{path}: empty split")
    if any(re.fullmatch(r"\d{6}", frame_id) is None for frame_id in ids):
        raise ValueError(f"{path}: frame identifiers must contain exactly six digits")
    if len(ids) != len(set(ids)):
        raise ValueError(f"{path}: duplicate frame identifiers")
    return ids


def frame_seed(seed: int, frame_id: str) -> int:
    """Вычисляет воспроизводимый seed для отдельного кадра."""
    payload = f"{int(seed)}:{frame_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], byteorder="little")


def load_image(path: str | Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.uint8).copy()


def save_image(path: str | Path, image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Images must have shape (height, width, 3) and dtype uint8")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(path)


def resolve_training_root(kitti_root: str | Path, *, require_images: bool = True) -> Path:
    """Находит каталог с разметкой и калибровкой KITTI."""
    root = Path(kitti_root).expanduser().resolve()
    folders = ("image_2", "label_2", "calib") if require_images else ("label_2", "calib")
    for candidate in (root / "training", root):
        if all((candidate / folder).is_dir() for folder in folders):
            return candidate
    raise FileNotFoundError(f"{root}: expected {', '.join(folders)} under training/ or at this path")


def image_path(training_root: str | Path, frame_id: str) -> Path:
    root = Path(training_root)
    for extension in (".png", ".jpg", ".jpeg"):
        candidate = root / "image_2" / f"{frame_id}{extension}"
        if candidate.is_file():
            return candidate
    raise FileNotFoundError(root / "image_2" / f"{frame_id}.png")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def attach_image(source: Path, destination: Path) -> None:
    """Использует ссылку или побайтовую копию, если ссылки недоступны."""
    if destination.is_symlink():
        if destination.resolve() != source.resolve():
            raise FileExistsError(f"{destination}: points to a different source image")
        return
    if destination.exists():
        if destination.stat().st_size != source.stat().st_size or _sha256(destination) != _sha256(source):
            raise FileExistsError(f"{destination}: differs from the source image")
        return
    try:
        destination.symlink_to(source.resolve())
    except OSError:
        shutil.copy2(source, destination)


def validate_sources(manifest: dict, *, full_hash: bool = False) -> None:
    """Сверяет исходные и подготовленные файлы с манифестом."""
    root = Path(manifest["source_root"])
    for relative_path, expected in manifest["source_files"].items():
        path = root / relative_path
        if not path.is_file():
            raise FileNotFoundError(f"Prepared source is missing: {path}")
        stat = path.stat()
        if full_hash or stat.st_size != expected["size"] or stat.st_mtime_ns != expected["mtime_ns"]:
            if _sha256(path) != expected["sha256"]:
                raise ValueError(f"Source changed after dataset preparation: {path}; rerun prepare in a new output directory")
    prepared_root = Path(manifest.get("prepared_root", "."))
    for relative_path, expected in manifest.get("prepared_images", {}).items():
        path = prepared_root / relative_path
        if path.is_symlink():
            if path.resolve() != (root / expected["source"]).resolve():
                raise ValueError(f"Prepared image points to another source: {path}")
        elif not path.is_file() or _sha256(path) != expected["sha256"]:
            raise ValueError(f"Prepared image changed or missing: {path}")
    for relative_path, expected in manifest.get("prepared_files", {}).items():
        path = prepared_root / relative_path
        if not path.is_file() or _sha256(path) != expected:
            raise ValueError(f"Prepared file changed or missing: {path}; rerun prepare in a new output directory")


def _yolo_labels(objects: Sequence[KittiObject], width: int, height: int) -> str:
    lines = []
    for obj in objects:
        if not obj.is_vehicle:
            continue
        left, top, right, bottom = obj.bbox
        left, right = np.clip([left, right], 0, width)
        top, bottom = np.clip([top, bottom], 0, height)
        if right <= left or bottom <= top:
            continue
        values = ((left + right) / (2 * width), (top + bottom) / (2 * height),
                  (right - left) / width, (bottom - top) / height)
        lines.append("0 " + " ".join(f"{value:.10f}" for value in values))
    return "\n".join(lines) + ("\n" if lines else "")


def split_frames(original_train: Sequence[str], test: Sequence[str], val_fraction: float, seed: int) -> dict:
    """Делит обучающие кадры на train и внутреннюю валидацию."""
    if not 0 < val_fraction < 1 or len(original_train) < 2:
        raise ValueError("Validation needs 0 < val_fraction < 1 and at least two source-training frames")
    count = min(len(original_train) - 1, max(1, int(round(len(original_train) * val_fraction))))
    validation = set(np.random.default_rng(seed).choice(sorted(original_train), size=count, replace=False).tolist())
    return {"train": sorted(set(original_train) - validation), "val": sorted(validation), "test": sorted(test)}


def prepare_dataset(
    kitti_root: str | Path,
    train_ids_path: str | Path,
    test_ids_path: str | Path,
    output_dir: str | Path,
    val_fraction: float = 0.1,
    seed: int = 0,
    expected_counts: bool = True,
) -> dict:
    """Переводит рамки в формат YOLO и сохраняет списки и контрольные суммы."""
    root = resolve_training_root(kitti_root)
    output = Path(output_dir).expanduser().resolve()
    original_train, test = read_ids(train_ids_path), read_ids(test_ids_path)
    if set(original_train) & set(test):
        raise ValueError("Training and test splits overlap")
    if expected_counts and (len(original_train), len(test)) != (3712, 3769):
        raise ValueError("Research protocol requires 3712 source-training and 3769 test frames")
    splits = split_frames(original_train, test, val_fraction, seed)
    previous_manifest = output / "manifest.json"
    if previous_manifest.exists():
        previous = json.loads(previous_manifest.read_text(encoding="utf-8"))
        if previous.get("ids") != splits or previous.get("source_root") != str(root):
            raise FileExistsError("Prepared dataset uses a different source or split; choose another output directory")

    records = {}
    source_files = {}
    label_digest, calibration_digest, image_digest = (hashlib.sha256() for _ in range(3))
    for frame_id in sorted(set(original_train) | set(test)):
        image = image_path(root, frame_id)
        labels = root / "label_2" / f"{frame_id}.txt"
        calibration = root / "calib" / f"{frame_id}.txt"
        objects = read_labels(labels)
        read_focal(calibration)
        with Image.open(image) as opened:
            width, height = opened.size
        records[frame_id] = (image, _yolo_labels(objects, width, height))
        hashes = {}
        for source in (image, labels, calibration):
            stat = source.stat()
            sha256 = _sha256(source)
            source_files[str(source.relative_to(root))] = {
                "size": stat.st_size, "mtime_ns": stat.st_mtime_ns, "sha256": sha256,
            }
            hashes[source] = sha256
        label_digest.update(f"{frame_id}:{hashes[labels]}\n".encode())
        calibration_digest.update(f"{frame_id}:{hashes[calibration]}\n".encode())
        image_digest.update(f"{frame_id}:{image.name}:{width}:{height}:{hashes[image]}\n".encode())

    for name, ids in splits.items():
        images = output / "images" / name
        labels = output / "labels" / name
        images.mkdir(parents=True, exist_ok=True)
        labels.mkdir(parents=True, exist_ok=True)
        expected_image_names = {records[frame_id][0].name for frame_id in ids}
        if any(p.name not in expected_image_names for p in images.iterdir() if p.is_file() or p.is_symlink()):
            raise FileExistsError(f"{images}: contains images outside the fixed split")
        for frame_id in ids:
            source_image, yolo = records[frame_id]
            attach_image(source_image, images / source_image.name)
            (labels / f"{frame_id}.txt").write_text(yolo, encoding="utf-8")
        split_path = output / "splits" / f"{name}.txt"
        split_path.parent.mkdir(parents=True, exist_ok=True)
        split_path.write_text("\n".join(ids) + "\n", encoding="utf-8")

    dataset_yaml = {
        "path": str(output), "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {0: "vehicle"},
    }
    data_path = output / "data.yaml"
    data_path.write_text(yaml.safe_dump(dataset_yaml, sort_keys=False), encoding="utf-8")
    manifest = {
        "format_version": 1,
        "source_root": str(root),
        "prepared_root": str(output),
        "seed": int(seed),
        "val_fraction": val_fraction,
        "protocol_counts_verified": bool(expected_counts),
        "counts": {"source_train": len(original_train), **{name: len(ids) for name, ids in splits.items()}},
        "ids": splits,
        "splits": {name: str(output / "splits" / f"{name}.txt") for name in splits},
        "data_yaml": str(data_path),
        "source_split_sha256": {"train": _sha256(Path(train_ids_path)), "test": _sha256(Path(test_ids_path))},
        "label_sha256": label_digest.hexdigest(),
        "calibration_sha256": calibration_digest.hexdigest(),
        "image_inventory_sha256": image_digest.hexdigest(),
        "source_files": source_files,
        "image_inventory_note": "Hash of IDs, names, dimensions and SHA-256 of every source image's complete bytes.",
        "training_labels": "All valid Car/Van/Truck boxes, including evaluation-ignored vehicles.",
        "evaluation_filter": "Car/Van/Truck; occlusion 0 or 1; truncation <= 0.3; bbox height >= 25 pixels.",
    }
    prepared_files = [data_path, *sorted((output / "labels").rglob("*.txt")),
                      *sorted((output / "splits").glob("*.txt"))]
    manifest["prepared_files"] = {str(path.relative_to(output)): _sha256(path) for path in prepared_files}
    manifest["prepared_images"] = {
        f"images/{name}/{records[frame_id][0].name}": {
            "source": str(records[frame_id][0].relative_to(root)),
            "sha256": source_files[str(records[frame_id][0].relative_to(root))]["sha256"],
        }
        for name, ids in splits.items() for frame_id in ids
    }
    manifest["dataset_sha256"] = hashlib.sha256(
        json.dumps({key: manifest[key] for key in ("ids", "label_sha256", "calibration_sha256", "image_inventory_sha256")},
                   sort_keys=True).encode()
    ).hexdigest()
    previous_manifest.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return manifest
