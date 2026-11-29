"""Горизонтальное размытие в линейной яркости."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .data import KittiObject, read_focal, read_labels, resolve_training_root

GAMMA = 2.2


def blur_length(focal_px: float, speed_kmh: float, exposure_ms: float, depth: float) -> int:
    """Длина следа в пикселях. Скорость и экспозиция переводятся в СИ."""
    values = (focal_px, speed_kmh, exposure_ms, depth)
    if not all(math.isfinite(float(value)) for value in values):
        raise ValueError("Blur parameters must be finite")
    if focal_px <= 0 or depth <= 0 or speed_kmh < 0 or exposure_ms < 0:
        raise ValueError("Require focal > 0, depth > 0, speed >= 0 and exposure >= 0")
    length = focal_px * (speed_kmh / 3.6) * (exposure_ms / 1000.0) / depth
    return int(math.floor(length + 0.5))


def _validate_image(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Images must be uint8 RGB arrays with shape (height, width, 3)")


def _linear(image: np.ndarray) -> np.ndarray:
    return np.power(image.astype(np.float32) / 255.0, GAMMA)


def _encoded(image: np.ndarray) -> np.ndarray:
    return np.floor(np.power(np.clip(image, 0.0, 1.0), 1.0 / GAMMA) * 255.0 + 0.5).astype(np.uint8)


def _horizontal_convolve(image: np.ndarray, length: int, direction: int) -> np.ndarray:
    """Одностороннее ядро. Правая привязка filter2D даёт след вправо."""
    if length < 2:
        return image.copy()
    if direction not in (-1, 1):
        raise ValueError("Direction must be -1 or +1")
    kernel = np.ones((1, length), dtype=np.float32) / length
    anchor = (length - 1 if direction == 1 else 0, 0)
    return cv2.filter2D(image, ddepth=-1, kernel=kernel, anchor=anchor, borderType=cv2.BORDER_CONSTANT)


def global_motion_blur(image: np.ndarray, length: int, direction: int = 1) -> np.ndarray:
    """Размывает весь кадр с отражением на границах."""
    _validate_image(image)
    if not isinstance(length, (int, np.integer)) or length < 0:
        raise ValueError("Kernel length must be a non-negative integer")
    if direction not in (-1, 1):
        raise ValueError("Direction must be -1 or +1")
    if length < 2:
        return image.copy()
    linear = _linear(image)
    kernel = np.ones((1, length), dtype=np.float32) / length
    anchor = (length - 1 if direction == 1 else 0, 0)
    result = cv2.filter2D(linear, -1, kernel, anchor=anchor, borderType=cv2.BORDER_REFLECT_101)
    return _encoded(result)


def _parameter(value: float | Mapping[int, float], obj: KittiObject) -> float:
    return float(value[obj.index]) if isinstance(value, Mapping) else float(value)


def local_motion_blur(
    image: np.ndarray,
    objects: Sequence[KittiObject],
    focal_px: float,
    speed_kmh: float | Mapping[int, float],
    exposure_ms: float | Mapping[int, float],
    rng: np.random.Generator,
) -> np.ndarray:
    """Размывает машины с Z > 0 от дальних к ближним. Рамки остаются исходными."""
    _validate_image(image)
    output = image.copy()
    height, width = output.shape[:2]
    for obj in sorted((o for o in objects if o.has_blur_depth), key=lambda o: (-o.depth, o.index)):
        # Направление выбирается и для L < 2, чтобы совпадать между условиями.
        direction = int(rng.choice((-1, 1)))
        length = blur_length(focal_px, _parameter(speed_kmh, obj), _parameter(exposure_ms, obj), obj.depth)
        x1 = max(0, min(width, int(math.floor(obj.bbox[0]))))
        y1 = max(0, min(height, int(math.floor(obj.bbox[1]))))
        x2 = max(0, min(width, int(math.ceil(obj.bbox[2]))))
        y2 = max(0, min(height, int(math.ceil(obj.bbox[3]))))
        if x2 <= x1 or y2 <= y1:
            continue
        if length < 2:
            # Резкая ближняя машина тоже перекрывает след дальней.
            output[y1:y2, x1:x2] = image[y1:y2, x1:x2]
            continue
        pad = 8
        left = max(0, x1 - (length - 1 if direction == -1 else 0) - pad)
        right = min(width, x2 + (length - 1 if direction == 1 else 0) + pad)
        top, bottom = max(0, y1 - pad), min(height, y2 + pad)
        patch = output[top:bottom, left:right]
        mask_u8 = np.zeros(patch.shape[:2], dtype=np.uint8)
        mask_u8[y1 - top:y2 - top, x1 - left:x2 - left] = 255
        mask = mask_u8.astype(np.float32) / 255.0
        # Telea работает с uint8. Освещение смешивается после перевода в линейную яркость.
        # Берём машину из резкого кадра, чтобы не захватить след дальней.
        linear = _linear(image[top:bottom, left:right])
        background = _linear(cv2.inpaint(patch, mask_u8, 3.0, cv2.INPAINT_TELEA))
        alpha = np.clip(_horizontal_convolve(mask, length, direction), 0.0, 1.0)
        foreground = _horizontal_convolve(linear * mask[..., None], length, direction)
        composite = foreground + (1.0 - alpha[..., None]) * background
        encoded = _encoded(composite)
        # Граница следа вычисляется геометрически, без ошибок округления свёртки.
        affected = np.zeros(mask.shape, dtype=bool)
        affected_left = max(0, x1 - (length - 1 if direction == -1 else 0)) - left
        affected_right = min(width, x2 + (length - 1 if direction == 1 else 0)) - left
        affected[y1 - top:y2 - top, affected_left:affected_right] = True
        output_patch = output[top:bottom, left:right]
        output_patch[affected] = encoded[affected]
    return output


def sample_training_parameters(
    objects: Sequence[KittiObject],
    rng: np.random.Generator,
    speed_range: tuple[float, float] = (0.0, 120.0),
    exposure_range: tuple[float, float] = (5.0, 33.0),
) -> tuple[dict[int, float], dict[int, float]]:
    """Выбирает скорость и экспозицию независимо для каждой машины."""
    if not (0 <= speed_range[0] <= speed_range[1] and 0 <= exposure_range[0] <= exposure_range[1]):
        raise ValueError("Parameter ranges must be ordered and non-negative")
    vehicles = [obj for obj in objects if obj.has_blur_depth]
    speed = {obj.index: float(rng.uniform(*speed_range)) for obj in vehicles}
    exposure = {obj.index: float(rng.uniform(*exposure_range)) for obj in vehicles}
    return speed, exposure


def build_length_pool(
    kitti_root: str | Path,
    ids: Sequence[str] | str | Path,
    output_path: str | Path,
    seed: int = 0,
    samples_per_object: int = 8,
) -> np.ndarray:
    """Собирает длины ядер P1 на train. Длины 0 и 1 входят в пул."""
    from .data import read_ids

    if samples_per_object < 1:
        raise ValueError("samples_per_object must be positive")
    root = resolve_training_root(kitti_root, require_images=False)
    frame_ids = read_ids(ids) if isinstance(ids, (str, Path)) else list(ids)
    if len(frame_ids) != len(set(frame_ids)):
        raise ValueError("Duplicate frame IDs in the length-pool split")
    rng = np.random.default_rng(seed)
    lengths = []
    digest = hashlib.sha256()
    for frame_id in sorted(frame_ids):
        labels_path = root / "label_2" / f"{frame_id}.txt"
        calibration_path = root / "calib" / f"{frame_id}.txt"
        digest.update(frame_id.encode())
        digest.update(labels_path.read_bytes())
        digest.update(calibration_path.read_bytes())
        objects = read_labels(labels_path)
        focal = read_focal(calibration_path)
        for _ in range(samples_per_object):
            speeds, exposures = sample_training_parameters(objects, rng)
            lengths.extend(blur_length(focal, speeds[o.index], exposures[o.index], o.depth)
                           for o in objects if o.has_blur_depth)
    if not lengths:
        raise ValueError("No vehicles found in the supplied training IDs")
    pool = np.asarray(lengths, dtype=np.int32)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("wb") as stream:
        np.save(stream, pool, allow_pickle=False)
    metadata = {
        "format_version": 1, "seed": int(seed), "samples_per_object": samples_per_object,
        "source_root": str(root), "frame_ids": sorted(frame_ids),
        "training_source_sha256": digest.hexdigest(), "count": len(pool),
        "min": int(pool.min()), "max": int(pool.max()),
        "includes_noop_lengths": True,
        "vehicle_depth_rule": "Include only vehicles with Z > 0",
        "speed_kmh": [0, 120], "exposure_ms": [5, 33],
        "sampling": "Uniform per vehicle for both speed and exposure; no augmentation-probability thinning.",
        "note": "Caller must use the final training split only; validation and test IDs are excluded.",
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return pool
