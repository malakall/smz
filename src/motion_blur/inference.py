"""Предсказания YOLO, восстановление кадров и замеры задержки."""

from __future__ import annotations

import functools
import hashlib
import importlib.util
import os
from pathlib import Path
import time
from typing import Any, Callable, Iterable

import numpy as np

from .runtime import resolve_device, synchronize


def _check_rgb(image: np.ndarray) -> None:
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an H×W×3 uint8 RGB image")


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Detector:
    """Детектор одного класса, обрабатывающий по одному кадру в FP32."""

    def __init__(self, weights: Path, device: str = "cpu", image_size: int = 640,
                 confidence: float = 0.001, nms_iou: float = 0.7) -> None:
        weights = Path(weights).resolve()
        if not weights.is_file():
            raise FileNotFoundError(weights)
        if not 0 <= confidence <= 1 or not 0 <= nms_iou <= 1:
            raise ValueError("Confidence and NMS IoU must be in [0, 1]")
        os.environ.setdefault("YOLO_CONFIG_DIR", str(weights.parent / "ultralytics_settings"))
        import torch
        from ultralytics import YOLO

        self.model = YOLO(str(weights))
        if len(self.model.names) != 1:
            raise ValueError("Use a KITTI fine-tuned single-class checkpoint, not the original COCO weights")
        self.device, self.image_size = resolve_device(device), int(image_size)
        # torch.device сохраняет выбранный индекс GPU в Ultralytics.
        self._model_device = torch.device(self.device)
        self.confidence, self.nms_iou = float(confidence), float(nms_iou)

    def predict(self, image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        _check_rgb(image)
        # Ultralytics ожидает массив изображения в BGR.
        result = self.model.predict(
            source=np.ascontiguousarray(image[..., ::-1]),
            imgsz=self.image_size,
            conf=self.confidence,
            iou=self.nms_iou,
            device=self._model_device,
            half=False,
            batch=1,
            classes=[0],
            max_det=300,
            augment=False,
            save=False,
            verbose=False,
        )[0]
        return result.boxes.xyxy.cpu().numpy().astype(np.float64), result.boxes.conf.cpu().numpy().astype(np.float64)


def _normalize_and_pad(image: np.ndarray) -> tuple[np.ndarray, tuple[int, int]]:
    """Нормализует изображение и дополняет края до кратности 32."""
    _check_rgb(image)
    height, width = image.shape[:2]
    normalized = image.astype(np.float32) / 127.5 - 1.0
    normalized = np.pad(normalized, ((0, (-height) % 32), (0, (-width) % 32), (0, 0)), mode="constant")
    return normalized.transpose(2, 0, 1)[None].copy(), (height, width)


class Deblurrer:
    """Адаптер FPN-Inception с опубликованными весами GoPro."""

    def __init__(self, repo_dir: Path, weights_path: Path, device: str = "cpu") -> None:
        model_file = Path(repo_dir).resolve() / "models" / "fpn_inception.py"
        weights_path = Path(weights_path).resolve()
        if not model_file.is_file():
            raise FileNotFoundError(f"Official DeblurGAN-v2 architecture not found: {model_file}")
        if not weights_path.is_file():
            raise FileNotFoundError(weights_path)
        import torch

        spec = importlib.util.spec_from_file_location("_motion_blur_deblurgan_fpn", model_file)
        if spec is None or spec.loader is None:
            raise ImportError(f"Cannot load {model_file}")
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
        except ImportError as exc:
            raise ImportError(
                "Install the deblur extras: pretrainedmodels==0.7.4, torchsummary==1.5.1, six==1.16.0"
            ) from exc
        # Веса GoPro содержат backbone, отдельная загрузка ImageNet лишняя.
        backbone_factory = module.inceptionresnetv2

        def architecture_only(*args: Any, **kwargs: Any) -> Any:
            kwargs["pretrained"] = None
            return backbone_factory(*args, **kwargs)

        module.inceptionresnetv2 = architecture_only
        norm = functools.partial(torch.nn.InstanceNorm2d, affine=False, track_running_stats=True)
        self.model = module.FPNInception(norm)
        checkpoint = torch.load(str(weights_path), map_location="cpu", weights_only=True)
        state = checkpoint.get("model", checkpoint) if isinstance(checkpoint, dict) else checkpoint
        if not isinstance(state, dict):
            raise ValueError("Expected the official checkpoint containing a 'model' state_dict")
        state = {key.removeprefix("module."): value for key, value in state.items()}
        self.model.load_state_dict(state, strict=True)
        self.device = resolve_device(device)
        self.model.to(self.device).float()
        # В официальном режиме P3 нормализация использует статистику текущего кадра.
        self.model.train(True)
        self.metadata = {
            "architecture": "official FPN-Inception",
            "model_file": str(model_file),
            "model_file_sha256": _file_sha256(model_file),
            "weights": str(weights_path),
            "weights_sha256": _file_sha256(weights_path),
            "training_mode_for_normalization": True,
            "padding": "bottom/right to next multiple of 32; zero in normalized space",
        }

    def __call__(self, image: np.ndarray) -> np.ndarray:
        import torch

        batch, (height, width) = _normalize_and_pad(image)
        with torch.inference_mode():
            prediction = self.model(torch.from_numpy(batch).to(self.device))
        array = prediction[0, :, :height, :width].detach().cpu().float().numpy().transpose(1, 2, 0)
        return np.clip((array + 1.0) * 127.5, 0, 255).astype(np.uint8)


def benchmark_pipeline(
    detector: Detector,
    images: Callable[[], Iterable[np.ndarray]],
    deblurrer: Callable[[np.ndarray], np.ndarray] | None = None,
    warmup: int = 10,
    repeats: int = 5,
) -> dict[str, Any]:
    """Измеряет время моделей отдельно. Чтение кадров остаётся вне замера."""
    if warmup < 0 or repeats < 1:
        raise ValueError("Warmup must be non-negative and repeats positive")
    first = next(iter(images()), None)
    if first is None:
        raise ValueError("Cannot benchmark an empty dataset")
    for _ in range(warmup):
        image = deblurrer(first) if deblurrer is not None else first
        detector.predict(image)
    synchronize(detector.device)
    passes = []
    for _ in range(repeats):
        deblur_seconds = detector_seconds = 0.0
        count = 0
        for original in images():
            synchronize(detector.device)
            started = time.perf_counter()
            image = deblurrer(original) if deblurrer is not None else original
            synchronize(detector.device)
            after_deblur = time.perf_counter()
            detector.predict(image)
            synchronize(detector.device)
            finished = time.perf_counter()
            deblur_seconds += after_deblur - started if deblurrer is not None else 0.0
            detector_seconds += finished - after_deblur
            count += 1
        if not count:
            raise ValueError("Image iterator became empty during benchmarking")
        passes.append({
            "frames": count,
            "deblur_ms": deblur_seconds * 1000 / count,
            "detector_ms": detector_seconds * 1000 / count,
            "total_ms": (deblur_seconds + detector_seconds) * 1000 / count,
        })
    return {
        "warmup": warmup,
        "repeats": repeats,
        "batch": 1,
        "precision": "FP32",
        "device": detector.device,
        "scope": "per-frame preprocessing, device transfers, model forward, NMS and output transfer; disk I/O and model loading excluded",
        "passes": passes,
        "median_ms": {key: float(np.median([p[key] for p in passes]))
                      for key in ("deblur_ms", "detector_ms", "total_ms")},
    }
