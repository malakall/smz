import json

import numpy as np
import pytest

from motion_blur.blur import (
    blur_length, build_length_pool, global_motion_blur, local_motion_blur,
    sample_training_parameters,
)
from motion_blur.data import KittiObject


def _car(index=0, bbox=(10, 8, 20, 22), depth=10, occlusion=0):
    return KittiObject(index, "Car", 0., occlusion, bbox, depth)


def test_physical_units_and_scaling():
    assert blur_length(721, 60, 20, 10) == 24
    assert blur_length(721, 90, 20, 10) == 36
    assert blur_length(721, 60, 20, 20) == 12
    assert blur_length(721, 60, 40, 10) == 48
    assert blur_length(721, 0, 33, 10) == 0
    assert blur_length(1, 3.6, 1000, 2) == 1


@pytest.mark.parametrize("parameters", [(721, 60, 20, 0), (721, -1, 20, 10), (float("nan"), 0, 20, 10)])
def test_invalid_physical_parameters(parameters):
    with pytest.raises(ValueError):
        blur_length(*parameters)


def test_zero_and_subpixel_blur_are_bit_identical():
    image = np.random.default_rng(7).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    for speed in (0., 1.):
        result = local_motion_blur(image, [_car()], 100., speed, 1., np.random.default_rng(0))
        np.testing.assert_array_equal(result, image)
    np.testing.assert_array_equal(global_motion_blur(image, 1), image)


@pytest.mark.parametrize("length", [3, 24, 100])
def test_local_blur_only_changes_object_and_directional_trail(length):
    image = np.full((32, 48, 3), 30, dtype=np.uint8)
    image[8:22, 10:20] = (180, 120, 80)
    car = _car()
    result = local_motion_blur(image, [car], 100., length * 36., 10., np.random.default_rng(0))
    outside = np.ones(image.shape[:2], dtype=bool)
    outside[8:22, 10:min(48, 20 + length - 1)] = False
    np.testing.assert_array_equal(result[outside], image[outside])
    assert np.any(result[8:22, 20:22] != image[8:22, 20:22])
    assert car.bbox == (10, 8, 20, 22)


def test_ignored_vehicles_are_still_blurred_and_reproducible():
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    image[8:22, 10:20] = 255
    car = _car(occlusion=2)
    first = local_motion_blur(image, [car], 100., 108., 10., np.random.default_rng(3))
    second = local_motion_blur(image, [car], 100., {0: 108.}, {0: 10.}, np.random.default_rng(3))
    assert car.ignored
    np.testing.assert_array_equal(first, second)
    assert np.any(first != image)


def test_unprojectable_ignored_vehicle_has_no_blur_or_pool_entry(tmp_path):
    root = tmp_path / "training"
    (root / "label_2").mkdir(parents=True)
    (root / "calib").mkdir()
    labels = root / "label_2/000000.txt"
    labels.write_text("Truck 1.0 0 0 2 2 15 28 3 2 10 0 1 -0.16 0\n"
                      "Car 0 0 0 16 2 32 28 1.5 1.7 4.2 0 1 10 0\n")
    (root / "calib/000000.txt").write_text("P2: 100 0 24 0 0 100 16 0 0 0 1 0\n")
    from motion_blur.data import read_labels

    truck, car = read_labels(labels)
    image = np.random.default_rng(1).integers(0, 256, (32, 48, 3), dtype=np.uint8)
    with_truck = local_motion_blur(image, [truck, car], 100, 72, 20, np.random.default_rng(0))
    only_car = local_motion_blur(image, [car], 100, 72, 20, np.random.default_rng(0))
    np.testing.assert_array_equal(with_truck, only_car)
    assert len(build_length_pool(tmp_path, ["000000"], tmp_path / "pool.npy", samples_per_object=4)) == 4


def test_global_blur_preserves_constant_radiance():
    image = np.full((18, 25, 3), (35, 110, 220), dtype=np.uint8)
    np.testing.assert_array_equal(global_motion_blur(image, 9), image)


def test_local_background_reconstruction_does_not_invent_edges_on_constant_scene():
    image = np.full((32, 48, 3), (30, 110, 220), dtype=np.uint8)
    result = local_motion_blur(image, [_car()], 100., 108., 10., np.random.default_rng(0))
    np.testing.assert_allclose(result.astype(float), image.astype(float), atol=1)


def test_global_blur_is_averaged_in_linear_light():
    image = np.zeros((10, 20, 3), dtype=np.uint8)
    image[:, 8:9] = 255
    result = global_motion_blur(image, 2, direction=1)
    assert abs(int(result[5, 8, 0]) - 186) <= 1
    assert abs(int(result[5, 9, 0]) - 186) <= 1
    assert result[5, 7, 0] == 0


def test_far_to_near_order_is_independent_of_input_annotation_order():
    image = np.zeros((32, 48, 3), dtype=np.uint8)
    image[8:22, 10:20] = 200
    image[10:25, 18:30] = 110
    cars = [_car(0), _car(1, (18, 10, 30, 25), 20)]
    first = local_motion_blur(image, cars, 100, 108, 10, np.random.default_rng(0))
    second = local_motion_blur(image, list(reversed(cars)), 100, 108, 10, np.random.default_rng(0))
    np.testing.assert_array_equal(first, second)


def test_stationary_near_vehicle_occludes_moving_far_trail():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[10:40, 20:65] = 220
    image[15:45, 40:70] = (255, 0, 0)
    far = _car(0, (20, 10, 65, 40), 20)
    near = _car(1, (40, 15, 70, 45), 10)
    result = local_motion_blur(image, [far, near], 200, {0: 120., 1: 0.}, 33,
                               np.random.default_rng(2))
    np.testing.assert_array_equal(result[15:45, 40:70], image[15:45, 40:70])
    assert np.any(result != image)


def test_moving_near_foreground_uses_original_not_far_blurred_pixels():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[10:40, 20:70] = 220
    image[15:45, 40:80] = (255, 0, 0)
    far = _car(0, (20, 10, 70, 40), 20)
    near = _car(1, (40, 15, 80, 45), 10)
    result = local_motion_blur(image, [far, near], 200, {0: 120., 1: 16.}, 33,
                               np.random.default_rng(0))
    np.testing.assert_array_equal(result[20:35, 43:50], image[20:35, 43:50])


def test_object_direction_stays_fixed_when_another_kernel_crosses_noop_threshold():
    image = np.zeros((50, 100, 3), dtype=np.uint8)
    image[2:7, 10:20] = 200
    image[20:35, 40:50] = 200
    far = _car(0, (10, 2, 20, 7), 100)
    near = _car(1, (40, 20, 50, 35), 10)
    # Смена L дальней машины не должна влиять на направление ближней.
    for speed in (15, 90):
        result = local_motion_blur(image, [far, near], 200, speed, 33,
                                   np.random.default_rng(1))
        np.testing.assert_array_equal(result[20:35, 38:40], image[20:35, 38:40])
        assert np.any(result[20:35, 50:52] != image[20:35, 50:52])


def test_training_parameters_follow_approved_per_vehicle_sampling():
    objects = [_car(0), _car(1), KittiObject(2, "Pedestrian", 0, 0, (1, 1, 3, 30), 10)]
    speeds, exposures = sample_training_parameters(objects, np.random.default_rng(42))
    assert set(speeds) == set(exposures) == {0, 1}
    assert all(0 <= value <= 120 for value in speeds.values())
    assert all(5 <= value <= 33 for value in exposures.values())
    assert speeds[0] != speeds[1] and exposures[0] != exposures[1]


def test_length_pool_uses_only_passed_training_frames(tmp_path):
    root = tmp_path / "training"
    for name in ("image_2", "label_2", "calib"):
        (root / name).mkdir(parents=True)
    (root / "label_2" / "000000.txt").write_text(
        "Car 0 0 0 10 8 20 22 1.5 1.8 4.2 0 1 1000000 0\n", encoding="utf-8"
    )
    (root / "calib" / "000000.txt").write_text("P2: 721 0 0 0 0 721 0 0 0 0 1 0\n", encoding="utf-8")
    path = tmp_path / "lengths.npy"
    pool = build_length_pool(root, ["000000"], path, samples_per_object=4)
    np.testing.assert_array_equal(pool, [0, 0, 0, 0])
    np.testing.assert_array_equal(np.load(path, allow_pickle=False), pool)
    metadata = json.loads(path.with_suffix(".json").read_text())
    assert metadata["frame_ids"] == ["000000"]
    assert metadata["includes_noop_lengths"] is True
