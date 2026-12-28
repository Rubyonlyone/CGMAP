"""Evaluate Linking Attacks against CGMAP outputs or other local probe images."""

import argparse
import csv
import json
import logging
from pathlib import Path
from pickle import UnpicklingError
import sys

import cv2
import numpy as np
from torch.utils.data import DataLoader

from .image_io import FaceImages
from .linking import extract_embeddings, score_linking, subject_id
from .models import BACKBONES, load_backbone, resolve_device

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cgmap.evaluate", description=__doc__)
    parser.add_argument("--evaluation", type=Path, required=True, help="Filled-in copy of evaluation.example.json.")
    parser.add_argument("--gallery-dir", type=Path, required=True, help="Root of the labeled gallery images.")
    parser.add_argument("--gallery-list", type=Path, required=True, help="Manifest of paths relative to --gallery-dir.")
    parser.add_argument("--probe-dir", type=Path, required=True, help="Root of the images to evaluate.")
    parser.add_argument("--probe-list", type=Path, required=True, help="Manifest of paths relative to --probe-dir.")
    parser.add_argument("--model", nargs=2, action="append", required=True, metavar=("NAME", "CHECKPOINT"),
                        help=f"Repeat to score each model independently. Choices: {', '.join(BACKBONES)}.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers.")
    parser.add_argument("--probe-lossless", action="store_true", help="Read CGMAP PNGs using the original probe list.")
    parser.add_argument("--csv-out", type=Path, help="Save the report to a new CSV file.")
    args = parser.parse_args(argv)
    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    for name, _ in args.model:
        if name not in BACKBONES:
            parser.error(f"unknown backbone {name!r}. Choose from {', '.join(BACKBONES)}")
    return args


def run(args: argparse.Namespace) -> None:
    settings = json.loads(args.evaluation.read_text(encoding="utf-8-sig"))
    fields = {"batch_size", "top_k"}
    if not isinstance(settings, dict) or settings.keys() != fields or any(
        type(value) is not int or value <= 0 for value in settings.values()
    ):
        raise ValueError(f"{args.evaluation}: provide positive integers for batch_size and top_k.")
    if args.csv_out is not None and args.csv_out.exists():
        raise FileExistsError(f"CSV output already exists: {args.csv_out}. Choose a new file.")

    device = resolve_device(args.device)
    gallery = FaceImages(args.gallery_dir, args.gallery_list)
    probe = FaceImages(args.probe_dir, args.probe_list, lossless=args.probe_lossless)
    if len(set(gallery.names)) != len(gallery) or len(set(probe.names)) != len(probe):
        raise ValueError("Evaluation image lists must contain unique paths.")
    if settings["top_k"] > len(gallery):
        raise ValueError(f"top_k exceeds the gallery size ({len(gallery)} images).")
    missing = {subject_id(name) for name in probe.names} - {subject_id(name) for name in gallery.names}
    if missing:
        raise ValueError(f"The gallery is missing {len(missing)} identities from the probe list.")

    options = dict(batch_size=settings["batch_size"], num_workers=args.workers,
                   shuffle=False, pin_memory=device.type == "cuda")
    gallery_loader = DataLoader(gallery, **options)
    probe_loader = DataLoader(probe, **options)
    gallery_subjects = [subject_id(name) for name in gallery.names]

    results = []
    for name, path in args.model:
        logger.info("Evaluating %s on %s with %d gallery and %d probe images", name, device, len(gallery), len(probe))
        model = load_backbone(name, Path(path), device)
        embeddings = np.concatenate([features for features, _ in extract_embeddings(model, gallery_loader, device)])
        metrics = score_linking(embeddings, gallery_subjects,
                                extract_embeddings(model, probe_loader, device), settings["top_k"])
        results.append({"model": name, "top_k": settings["top_k"], **metrics})
        del model

    writer = csv.DictWriter(sys.stdout, fieldnames=list(results[0]))
    writer.writeheader()
    writer.writerows(results)
    if args.csv_out is not None:
        args.csv_out.parent.mkdir(parents=True, exist_ok=True)
        with args.csv_out.open("x", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, fieldnames=list(results[0]))
            writer.writeheader()
            writer.writerows(results)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    args = parse_args(argv)
    try:
        run(args)
    except (OSError, ValueError, RuntimeError, UnpicklingError, cv2.error) as exc:
        logger.error("%s", exc)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
