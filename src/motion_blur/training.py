"""Адаптер обучения B0, P1 и P2 для Ultralytics."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
from typing import Any, Callable

import numpy as np


TRAIN_DEFAULTS: dict[str, Any] = {
    "model": "yolov8s.pt",
    "imgsz": 640,
    "batch": 16,
    "epochs": 50,
    "patience": 10,
    "optimizer": "SGD",
    "lr0": 0.01,
    "lrf": 0.01,
    "momentum": 0.937,
    "weight_decay": 0.0005,
    "warmup_epochs": 3.0,
    "hsv_h": 0.015,
    "hsv_s": 0.7,
    "hsv_v": 0.4,
    "translate": 0.1,
    "scale": 0.5,
    "fliplr": 0.5,
    "flipud": 0.0,
    "degrees": 0.0,
    "shear": 0.0,
    "perspective": 0.0,
    "mosaic": 1.0,
    "close_mosaic": 10,
    "mixup": 0.0,
    "copy_paste": 0.0,
    "workers": 0,
    "cache": False,
    "deterministic": True,
    "amp": False,
    "rect": False,
    "single_cls": True,
    "val": True,
    "save": True,
    "plots": False,
    "verbose": False,
    "exist_ok": False,
    "device": "cpu",
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _remove_albumentations(transform: Any) -> None:
    """Убирает встроенную аугментацию с размытием из цепочки."""
    transforms = getattr(transform, "transforms", None)
    if not isinstance(transforms, list):
        return
    transform.transforms = [t for t in transforms if type(t).__name__ != "Albumentations"]
    for child in transform.transforms:
        _remove_albumentations(child)
        pre_transform = getattr(child, "pre_transform", None)
        if pre_transform is not None:
            _remove_albumentations(pre_transform)


def _dataset_class(base_class: type) -> type:
    """Создаёт адаптер набора с размытием до mosaic."""

    class MotionBlurDataset(base_class):
        def __init__(
            self,
            *args: Any,
            blur_method: str,
            kitti_root: Path,
            blur_seed: int,
            length_pool: np.ndarray | None,
            **kwargs: Any,
        ) -> None:
            from .data import resolve_training_root

            self.blur_method = blur_method
            self.kitti_root = resolve_training_root(kitti_root)
            self.blur_rng = np.random.default_rng(blur_seed)
            self.length_pool = length_pool
            self.metadata_cache: dict[str, tuple[list[Any], float]] = {}
            # Каждый проход выбирает аугментацию заново, поэтому кадры не кешируем.
            kwargs["cache"] = False
            super().__init__(*args, **kwargs)

        def build_transforms(self, hyp: Any = None) -> Any:
            transforms = super().build_transforms(hyp)
            _remove_albumentations(transforms)
            return transforms

        def _augment_original(self, rgb: np.ndarray, frame_id: str) -> np.ndarray:
            if not self.augment or self.blur_method == "B0":
                return rgb
            if self.blur_rng.random() >= 0.5:
                return rgb
            from .blur import global_motion_blur, local_motion_blur, sample_training_parameters
            from .data import read_focal, read_labels

            if self.blur_method == "P2":
                if self.length_pool is None or not len(self.length_pool):
                    raise ValueError("P2 requires a non-empty length pool from training frames only")
                length = int(self.blur_rng.choice(self.length_pool))
                direction = int(self.blur_rng.choice([-1, 1]))
                return global_motion_blur(rgb, length, direction=direction)
            if frame_id not in self.metadata_cache:
                objects = read_labels(self.kitti_root / "label_2" / f"{frame_id}.txt")
                focal = read_focal(self.kitti_root / "calib" / f"{frame_id}.txt")
                self.metadata_cache[frame_id] = (objects, focal)
            objects, focal = self.metadata_cache[frame_id]
            speeds, exposures = sample_training_parameters(objects, self.blur_rng)
            return local_motion_blur(rgb, objects, focal, speeds, exposures, self.blur_rng)

        def load_image(self, i: int, rect_mode: bool = True) -> tuple[np.ndarray, tuple[int, int], tuple[int, int]]:
            import cv2

            path = Path(self.im_files[i])
            bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
            if bgr is None:
                raise FileNotFoundError(f"Cannot read training image: {path}")
            h0, w0 = bgr.shape[:2]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            # Размытие рассчитывается в координатах исходного кадра до mosaic.
            rgb = self._augment_original(rgb, path.stem)
            bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
            if rect_mode:
                ratio = self.imgsz / max(h0, w0)
                if ratio != 1:
                    width = min(math.ceil(w0 * ratio), self.imgsz)
                    height = min(math.ceil(h0 * ratio), self.imgsz)
                    bgr = cv2.resize(bgr, (width, height), interpolation=cv2.INTER_LINEAR)
            elif not (h0 == w0 == self.imgsz):
                bgr = cv2.resize(bgr, (self.imgsz, self.imgsz), interpolation=cv2.INTER_LINEAR)
            # Mosaic берёт индексы из этого буфера.
            if self.augment:
                self.buffer.append(i)
                if 1 < len(self.buffer) >= self.max_buffer_length:
                    self.buffer.pop(0)
            return bgr, (h0, w0), bgr.shape[:2]

    return MotionBlurDataset


def _trainer_class(dataset_class: type, method: str, kitti_root: Path, seed: int, length_pool: np.ndarray | None) -> type:
    from ultralytics.models.yolo.detect import DetectionTrainer
    from ultralytics.utils import colorstr
    from ultralytics.utils.torch_utils import de_parallel

    class ExperimentTrainer(DetectionTrainer):
        def build_dataset(self, img_path: Any, mode: str = "train", batch: int | None = None) -> Any:
            stride = max(int(de_parallel(self.model).stride.max() if self.model else 0), 32)
            return dataset_class(
                img_path=img_path,
                imgsz=self.args.imgsz,
                batch_size=batch,
                augment=mode == "train",
                hyp=self.args,
                rect=mode == "val",
                cache=False,
                single_cls=True,
                stride=stride,
                pad=0.0 if mode == "train" else 0.5,
                prefix=colorstr(f"{mode}: "),
                task="detect",
                classes=None,
                data=self.data,
                fraction=self.args.fraction if mode == "train" else 1.0,
                blur_method=method if mode == "train" else "B0",
                kitti_root=kitti_root,
                blur_seed=seed,
                length_pool=length_pool,
            )

        def validate(self) -> tuple[dict[str, float], float]:
            # Выбор весов и ранняя остановка зависят только от mAP50–95.
            metrics = self.validator(self)
            metrics.pop("fitness", None)
            metric_name = "metrics/mAP50-95(B)"
            if metric_name not in metrics:
                raise RuntimeError(f"Validation did not return {metric_name}; check pinned Ultralytics")
            fitness = float(metrics[metric_name])
            if self.best_fitness is None or self.best_fitness < fitness:
                self.best_fitness = fitness
            return metrics, fitness

    return ExperimentTrainer


def train_model(
    prepared_dir: Path,
    kitti_root: Path,
    output_dir: Path,
    method: str,
    seed: int,
    length_pool_path: Path | None = None,
    train_options: dict[str, Any] | None = None,
    batch_callback: Callable[[Any], None] | None = None,
) -> Path:
    """Обучает один вариант с заданным seed и возвращает путь к лучшим весам."""
    if method not in {"B0", "P1", "P2"}:
        raise ValueError("Trainable methods are B0, P1 and P2; P3 reuses B0")
    options = {**TRAIN_DEFAULTS, **(train_options or {})}
    if options["workers"] != 0:
        raise ValueError("This reproducible single-process adapter requires workers=0")
    if options.get("cache"):
        raise ValueError("Image caching is disabled to preserve fresh pre-mosaic augmentation")
    if isinstance(options.get("device"), (list, tuple)) or "," in str(options.get("device")):
        raise ValueError("Use one device per run")
    from .runtime import resolve_device

    options["device"] = resolve_device(options["device"])
    prepared_dir, output_dir = Path(prepared_dir).resolve(), Path(output_dir).resolve()
    data_yaml = prepared_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"Prepare the dataset first: missing {data_yaml}")
    if method == "P2" and length_pool_path is None:
        raise ValueError("P2 requires length_pool_path generated from the training split")
    length_pool = None if length_pool_path is None else np.load(length_pool_path, allow_pickle=False).reshape(-1)
    if method == "P2" and (not len(length_pool) or np.any(~np.isfinite(length_pool)) or np.any(length_pool < 0)):
        raise ValueError("Invalid P2 length pool")
    output_dir.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("YOLO_CONFIG_DIR", str(output_dir / "ultralytics_settings"))
    import torch
    import ultralytics
    from ultralytics.data.dataset import YOLODataset

    if ultralytics.__version__ != "8.3.0":
        raise RuntimeError("The training adapter requires ultralytics==8.3.0; install the locked requirements")
    options.update(
        data=str(data_yaml),
        project=str(output_dir),
        name=f"{method}_seed{seed}",
        seed=int(seed),
    )
    trainer_type = _trainer_class(_dataset_class(YOLODataset), method, Path(kitti_root), seed, length_pool)
    # torch.device сохраняет выбранный индекс GPU в Ultralytics.
    trainer = trainer_type(overrides={**options, "device": torch.device(options["device"])})
    if batch_callback is not None:
        trainer.add_callback("on_train_batch_end", batch_callback)
    run_dir = Path(trainer.save_dir)
    metadata = {
        "status": "running",
        "method": method,
        "seed": seed,
        "options": options,
        "augmentation_probability": 0.5 if method != "B0" else 0.0,
        "augmentation_stage": "original resolution, before resize and mosaic",
        "builtin_albumentations": False,
        "checkpoint_selection": "sharp validation mAP50-95",
        "prepared_manifest_sha256": file_sha256(prepared_dir / "manifest.json") if (prepared_dir / "manifest.json").is_file() else None,
        "length_pool_sha256": file_sha256(Path(length_pool_path)) if method == "P2" else None,
        "initial_weights_sha256": file_sha256(Path(options["model"])) if Path(options["model"]).is_file() else None,
        "versions": {name: importlib.metadata.version(name) for name in ("ultralytics", "torch", "torchvision", "numpy", "opencv-python")},
    }
    manifest = run_dir / "experiment.json"
    manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    try:
        trainer.train()
        best = Path(trainer.best)
        if not best.is_file():
            raise RuntimeError("Training ended without best.pt")
        metadata.update(status="complete", best_weights=str(best), best_weights_sha256=file_sha256(best))
    except BaseException as exc:
        metadata.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        initial_weights = Path(options["model"])
        if initial_weights.is_file():
            metadata["initial_weights_sha256"] = file_sha256(initial_weights)
        manifest.write_text(json.dumps(metadata, indent=2, ensure_ascii=False, default=str), encoding="utf-8")
    return best
