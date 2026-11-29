"""Проверка контрольных сумм весов и примера P3 на CPU."""

import argparse
from pathlib import Path
import warnings

import numpy as np

from motion_blur.config import write_json
from motion_blur.data import load_image
from motion_blur.inference import Deblurrer
from motion_blur.pipeline import file_hash

COCO_SHA = "1f47a78bf100391c2a140b7ac73a1caae18c32779be7d310658112f7ac9aa78a"
GOPRO_SHA = "0ab85a0419534bca6c8bee65eff3c163313e647b4577d493d679aa31169b0eea"
AUTHOR_IMAGE_SHA = "25f9f8d31e06d8904e017509f9f5ba0e5c3c32a2985ba502d628fc8dbf607bf4"
P3_SOURCE_SHA = "baf7f973519c30644e6ba0f95ef73376963991c34bfc533e32dcc94fe15e51a0"


def verify_hash(path: Path, expected: str) -> str:
    actual = file_hash(path)
    if actual != expected:
        raise ValueError(f"Unexpected SHA-256 for {path}: {actual}")
    return actual


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coco", type=Path, default=Path("yolov8s.pt"))
    parser.add_argument("--gopro", type=Path, default=Path("weights/fpn_inception.h5"))
    parser.add_argument("--repository", type=Path, default=Path("external/DeblurGANv2"))
    parser.add_argument("--p3-forward", action="store_true")
    parser.add_argument("--output", type=Path, default=Path("artifacts/pretrained_check.json"))
    args = parser.parse_args()
    result = {"coco_weights_sha256": verify_hash(args.coco, COCO_SHA),
              "gopro_weights_sha256": verify_hash(args.gopro, GOPRO_SHA), "scientific_result": False}
    if args.p3_forward:
        verify_hash(args.repository / "models/fpn_inception.py", P3_SOURCE_SHA)
        sample = args.repository / "test_img/000027.png"
        verify_hash(sample, AUTHOR_IMAGE_SHA)
        pixels = load_image(sample)
        with warnings.catch_warnings(record=True) as caught:
            generator = Deblurrer(args.repository, args.gopro, device="cpu")
            restored = generator(pixels)
        assert restored.shape == pixels.shape and restored.dtype == np.uint8
        result["p3_sample"] = {"input_shape": list(pixels.shape), "output_shape": list(restored.shape),
                               "output_dtype": str(restored.dtype), "min": int(restored.min()),
                               "max": int(restored.max()), "model_sha256": P3_SOURCE_SHA,
                               "input_sha256": AUTHOR_IMAGE_SHA, "warnings": [str(item.message) for item in caught]}
    write_json(args.output, result)
    print(args.output)


if __name__ == "__main__":
    main()
