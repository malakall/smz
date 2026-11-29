"""Проверки адаптеров моделей на небольших входах."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from motion_blur.inference import (
    _normalize_and_pad,
)
from motion_blur.runtime import _torch_device_name, experiment_device, resolve_device, synchronize
from motion_blur.training import TRAIN_DEFAULTS, _dataset_class, _remove_albumentations, _trainer_class


def test_approved_training_parameters():
    assert TRAIN_DEFAULTS["model"] == "yolov8s.pt"
    assert TRAIN_DEFAULTS["epochs"] == 50
    assert TRAIN_DEFAULTS["optimizer"] == "SGD"
    assert TRAIN_DEFAULTS["imgsz"] == 640
    assert TRAIN_DEFAULTS["close_mosaic"] == 10
    assert TRAIN_DEFAULTS["amp"] is False
    assert TRAIN_DEFAULTS["cache"] is False


def test_deblur_normalization_padding_and_already_aligned_shape():
    image = np.zeros((33, 65, 3), dtype=np.uint8)
    image[0, 0] = [0, 127, 255]
    batch, shape = _normalize_and_pad(image)
    assert shape == (33, 65)
    assert batch.shape == (1, 3, 64, 96)
    np.testing.assert_allclose(batch[0, :, 0, 0], [-1, 127 / 127.5 - 1, 1], atol=1e-7)
    assert np.all(batch[:, :, 33:, :] == 0)
    assert _normalize_and_pad(np.zeros((32, 64, 3), np.uint8))[0].shape == (1, 3, 32, 64)


def test_deblur_rejects_float_or_grayscale_input():
    with pytest.raises(ValueError, match="uint8 RGB"):
        _normalize_and_pad(np.zeros((32, 32, 3), dtype=float))
    with pytest.raises(ValueError, match="uint8 RGB"):
        _normalize_and_pad(np.zeros((32, 32), dtype=np.uint8))


def test_deblur_normalizes_yolo_device_syntax_for_pytorch():
    assert _torch_device_name("0") == "cuda:0"
    assert _torch_device_name("1") == "cuda:1"
    assert _torch_device_name("cuda:0") == "cuda:0"
    assert _torch_device_name("mps") == "mps"
    assert _torch_device_name("cpu") == "cpu"


@pytest.mark.parametrize("first_gpu,second_gpu,expected", [
    (True, True, "cuda:0"), (False, True, "mps"), (False, False, "cpu"),
])
def test_auto_selects_an_available_compute_device(monkeypatch, first_gpu, second_gpu, expected):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: first_gpu)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: second_gpu)
    assert resolve_device("auto") == expected
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("requested", ["0", "mps"])
def test_explicit_unavailable_accelerator_never_silently_uses_cpu(monkeypatch, requested):
    import torch

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(ValueError, match="unavailable"):
        resolve_device(requested)


def test_training_and_evaluation_cannot_select_different_devices(monkeypatch):
    import torch

    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    with pytest.raises(ValueError, match="same device"):
        experiment_device({"training": {"device": "cpu"}, "evaluation": {"device": "mps"}})


def test_timing_synchronizes_the_selected_gpu_index(monkeypatch):
    import torch

    called = []
    monkeypatch.setattr(torch.cuda, "synchronize", called.append)
    synchronize("cuda:1")
    assert called == ["cuda:1"]


def test_ultralytics_preserves_an_explicit_torch_device_without_visibility_remapping(monkeypatch):
    import os
    import torch
    from ultralytics.utils.torch_utils import select_device

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0,1")
    selected = torch.device("cuda:1")
    assert select_device(selected) == selected
    assert os.environ["CUDA_VISIBLE_DEVICES"] == "0,1"


def test_builtin_albumentations_removed_recursively_without_global_patch():
    Albumentations = type("Albumentations", (), {})
    keep = object()
    nested = SimpleNamespace(transforms=[Albumentations(), keep])
    root = SimpleNamespace(transforms=[Albumentations(), nested])
    unaffected = SimpleNamespace(transforms=[Albumentations()])
    _remove_albumentations(root)
    assert root.transforms == [nested]
    assert nested.transforms == [keep]
    assert len(unaffected.transforms) == 1


@pytest.fixture
def fake_dataset(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    from motion_blur import data

    image_file = tmp_path / "000001.png"
    rgb = np.full((40, 80, 3), 10, dtype=np.uint8)
    cv2.imwrite(str(image_file), rgb)
    monkeypatch.setattr(data, "resolve_training_root", lambda p: Path(p))

    class Base:
        def __init__(self, **kwargs):
            self.augment = kwargs.get("augment", True)
            self.imgsz = kwargs.get("imgsz", 40)
            self.im_files = [str(image_file)]
            self.buffer = []
            self.max_buffer_length = 8
            self.cached_argument = kwargs["cache"]

        def build_transforms(self, hyp=None):
            return SimpleNamespace(transforms=[])

    instance = _dataset_class(Base)(blur_method="P2", kitti_root=tmp_path, blur_seed=0, length_pool=np.array([3]))
    return instance, rgb


def test_training_blur_uses_original_coordinates_before_resize(fake_dataset):
    dataset, original = fake_dataset
    shapes = []

    def apply(image, frame_id):
        shapes.append((image.shape, frame_id))
        return image + 1

    dataset._augment_original = apply
    result, before, after = dataset.load_image(0)
    assert shapes == [((40, 80, 3), "000001")]
    assert before == (40, 80)
    assert after == (20, 40)
    assert result.shape == (20, 40, 3)
    assert np.all(result == 11)
    assert dataset.cached_argument is False
    assert dataset.buffer == [0]


def test_reload_never_accumulates_augmentation(fake_dataset):
    dataset, _ = fake_dataset
    dataset._augment_original = lambda image, frame_id: image + 10
    first = dataset.load_image(0)[0]
    second = dataset.load_image(0)[0]
    np.testing.assert_array_equal(first, second)
    assert np.all(second == 20)


def test_sharp_validation_and_baseline_do_not_use_blur(fake_dataset):
    dataset, original = fake_dataset
    dataset.augment = False
    np.testing.assert_array_equal(dataset._augment_original(original.copy(), "000001"), original)
    dataset.augment = True
    dataset.blur_method = "B0"
    np.testing.assert_array_equal(dataset._augment_original(original.copy(), "000001"), original)


def test_checkpoint_selection_uses_map50_95_not_upstream_fitness(tmp_path):
    pytest.importorskip("ultralytics")
    trainer_class = _trainer_class(object, "B0", tmp_path, 0, None)
    trainer = object.__new__(trainer_class)
    trainer.best_fitness = 0.2
    trainer.validator = lambda _: {"fitness": 0.99, "metrics/mAP50-95(B)": 0.3, "metrics/mAP50(B)": 0.9}
    metrics, fitness = trainer.validate()
    assert fitness == 0.3
    assert trainer.best_fitness == 0.3
    assert "fitness" not in metrics


@pytest.mark.integration
def test_deblur_adapter_loads_state_and_crops_back_without_resizing(tmp_path):
    torch = pytest.importorskip("torch")
    from motion_blur.inference import Deblurrer

    models = tmp_path / "models"
    models.mkdir()
    (models / "fpn_inception.py").write_text(
        "import torch\n"
        "def inceptionresnetv2(*args, **kwargs): return None\n"
        "class FPNInception(torch.nn.Module):\n"
        "    def __init__(self, norm_layer):\n"
        "        super().__init__()\n"
        "        self.offset = torch.nn.Parameter(torch.zeros(1))\n"
        "    def forward(self, x): return x + self.offset\n"
    )
    weights = tmp_path / "fake_weights.h5"
    torch.save({"model": {"offset": torch.zeros(1)}}, weights)
    adapter = Deblurrer(tmp_path, weights, "cpu")
    original = np.full((35, 67, 3), 204, dtype=np.uint8)
    restored = adapter(original)
    assert restored.shape == original.shape
    np.testing.assert_allclose(restored, original, atol=1)
    assert adapter.model.training is True
    assert len(adapter.metadata["model_file_sha256"]) == 64
    assert len(adapter.metadata["weights_sha256"]) == 64


@pytest.mark.integration
def test_real_ultralytics_dataset_preserves_augmentation_boundary(tmp_path, monkeypatch):
    pytest.importorskip("ultralytics")
    import cv2
    from ultralytics.cfg import get_cfg
    from ultralytics.data.dataset import YOLODataset

    for name in ("images", "labels", "label_2", "calib", "image_2"):
        (tmp_path / name).mkdir()
    cv2.imwrite(str(tmp_path / "images" / "000001.png"), np.full((40, 80, 3), 100, np.uint8))
    (tmp_path / "labels" / "000001.txt").write_text("0 0.5 0.5 0.25 0.5\n")
    dataset = _dataset_class(YOLODataset)(
        img_path=str(tmp_path / "images"), imgsz=64, augment=True, hyp=get_cfg(),
        batch_size=1, data={"names": {0: "vehicle"}}, task="detect",
        blur_method="P2", kitti_root=tmp_path, blur_seed=0, length_pool=np.array([3]),
    )
    calls = []
    monkeypatch.setattr(dataset, "_augment_original", lambda image, frame: (calls.append(image.shape) or image))
    batch = dataset[0]
    assert calls and all(shape == (40, 80, 3) for shape in calls)
    assert batch["img"].shape == (3, 64, 64)
    assert all(type(t).__name__ != "Albumentations" for t in dataset.transforms.transforms)
