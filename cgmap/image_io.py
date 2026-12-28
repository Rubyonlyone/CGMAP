"""Aligned face datasets and anonymized image output."""

from pathlib import Path, PureWindowsPath

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

IMAGE_SIZE = 112
PIXEL_MEAN = 127.5
PIXEL_SCALE = 128.0


def lossless_path(relative: Path) -> Path:
    if relative.suffix.lower() == ".png":
        return relative
    return relative.with_name(relative.name + ".png")


class FaceImages(Dataset):
    def __init__(self, root: Path, manifest: Path, *, lossless: bool = False):
        self.root = root.resolve()
        if not self.root.is_dir():
            raise ValueError(f"Image root is not a directory: {root}")
        self.names = []
        self.paths = []
        for line_number, line in enumerate(manifest.read_text(encoding="utf-8-sig").splitlines(), 1):
            name = line.strip().replace("\\", "/")
            if not name:
                continue
            relative = Path(name)
            if PureWindowsPath(name).anchor or ".." in relative.parts or relative == Path("."):
                raise ValueError(f"{manifest}:{line_number}: expected a relative image path.")
            filename = lossless_path(relative) if lossless else relative
            path = (self.root / filename).resolve()
            if not path.is_relative_to(self.root):
                raise ValueError(f"{manifest}:{line_number}: image is outside {root}.")
            if not path.is_file():
                raise FileNotFoundError(f"{manifest}:{line_number}: image not found: {path}")
            self.names.append(relative.as_posix())
            self.paths.append(path)
        if not self.paths:
            raise ValueError(f"Image list is empty: {manifest}")

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, str]:
        path = self.paths[index]
        image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
        if image is None or image.dtype != np.uint8 or image.shape != (IMAGE_SIZE, IMAGE_SIZE, 3):
            raise ValueError(f"Expected an aligned {IMAGE_SIZE}x{IMAGE_SIZE} 8-bit color image: {path}")
        normalized = (image.transpose(2, 0, 1).astype(np.float32) - PIXEL_MEAN) / PIXEL_SCALE
        return torch.from_numpy(normalized), self.names[index]


def output_paths(
    root: Path, target: FaceImages, probe: FaceImages, *, lossless: bool, overwrite: bool,
) -> dict[str, Path]:
    root = root.resolve()
    input_paths = set(target.paths) | set(probe.paths)
    destinations = {}
    occupied = set()
    for name in probe.names:
        relative = Path(name)
        if lossless:
            relative = lossless_path(relative)
        path = (root / relative).resolve()
        if not path.is_relative_to(root) or path in input_paths:
            raise ValueError(f"Output would escape its directory or replace an input image: {path}")
        if path in occupied:
            raise ValueError(f"Duplicate output path: {path}")
        if path.exists() and (not overwrite or not path.is_file()):
            raise FileExistsError(f"Output already exists: {path}. Use --overwrite to replace files.")
        if not cv2.haveImageWriter(str(path)):
            raise ValueError(f"Unsupported output image extension: {path}. Use --lossless for PNG.")
        occupied.add(path)
        destinations[name] = path
    return destinations


def save_batch(
    paths: list[Path], images: torch.Tensor, originals: torch.Tensor, *,
    lossless: bool, epsilon: float,
) -> None:
    pixels = images.detach().cpu().permute(0, 2, 3, 1).numpy() * PIXEL_SCALE + PIXEL_MEAN
    if lossless:
        original_pixels = originals.cpu().permute(0, 2, 3, 1).numpy() * PIXEL_SCALE + PIXEL_MEAN
        radius = int(epsilon)
        pixels = np.clip(np.rint(pixels), original_pixels - radius, original_pixels + radius)
    pixels = np.clip(pixels, 0, 255).astype(np.uint8)

    for path, image in zip(paths, pixels, strict=True):
        ok, encoded = cv2.imencode(path.suffix.lower(), image)
        if not ok:
            raise OSError(f"Could not encode output image: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(encoded.tobytes())
