"""Command-line entry point for applying CGMAP to aligned face images."""

import argparse
import logging
from pathlib import Path
from pickle import UnpicklingError

import cv2
from torch.utils.data import DataLoader

from .config import read_experiment
from .image_io import FaceImages, output_paths, save_batch
from .models import BACKBONES, load_backbone, resolve_device
from .perturbation import cluster_targets, perturb_batch

logger = logging.getLogger(__name__)


def parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m cgmap.anonymize", description=__doc__)
    parser.add_argument("--target-dir", type=Path, required=True, help="Root of the target images used for clustering.")
    parser.add_argument("--target-list", type=Path, required=True, help="Manifest of paths relative to --target-dir.")
    parser.add_argument("--probe-dir", type=Path, required=True, help="Root of the probe images to anonymize.")
    parser.add_argument("--probe-list", type=Path, required=True, help="Ordered manifest of paths relative to --probe-dir.")
    parser.add_argument("--out-dir", type=Path, required=True, help="Destination for anonymized images.")
    parser.add_argument("--experiment", type=Path, required=True, help="Filled-in copy of experiment.example.json.")
    parser.add_argument("--model", nargs=2, action="append", required=True, metavar=("NAME", "CHECKPOINT"),
                        help=f"Repeat in ensemble order. First model clusters targets. Choices: {', '.join(BACKBONES)}.")
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda, or cuda:N.")
    parser.add_argument("--workers", type=int, default=0, help="Data loader workers per stage.")
    parser.add_argument("--lossless", action="store_true", help="Write PNGs and enforce the integer pixel budget.")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing output files.")
    args = parser.parse_args(argv)

    if args.workers < 0:
        parser.error("--workers must be nonnegative")
    for name, _ in args.model:
        if name not in BACKBONES:
            parser.error(f"unknown backbone {name!r}. Choose from {', '.join(BACKBONES)}")
    return args


def run(args: argparse.Namespace) -> None:
    settings = read_experiment(args.experiment)
    device = resolve_device(args.device)
    target = FaceImages(args.target_dir, args.target_list)
    probe = FaceImages(args.probe_dir, args.probe_list)
    destinations = output_paths(args.out_dir, target, probe, lossless=args.lossless, overwrite=args.overwrite)

    loader_options = dict(num_workers=args.workers, shuffle=False, pin_memory=device.type == "cuda")
    target_loader = DataLoader(target, batch_size=settings.target_batch_size, **loader_options)
    probe_loader = DataLoader(probe, batch_size=settings.probe_batch_size, **loader_options)

    logger.info("Using %s with models %s", device, ", ".join(name for name, _ in args.model))
    first_name, first_checkpoint = args.model[0]
    first_model = load_backbone(first_name, Path(first_checkpoint), device)
    logger.info("Extracting embeddings for %d target images", len(target))
    clusters = cluster_targets(first_model, target_loader, device, components=settings.pca_components,
                               radius=settings.dbscan_eps, min_samples=settings.dbscan_min_samples,
                               seed=settings.pca_seed)

    models = [first_model] + [load_backbone(name, Path(path), device) for name, path in args.model[1:]]
    for step, (images, names) in enumerate(probe_loader, 1):
        perturbed = perturb_batch(images.to(device, non_blocking=True), models, clusters,
                                  iterations=settings.iterations, epsilon=settings.epsilon,
                                  step_size=settings.step_size)
        save_batch([destinations[name] for name in names], perturbed, images,
                   lossless=args.lossless, epsilon=settings.epsilon)
        logger.info("Saved batch %d/%d (%d images)", step, len(probe_loader), len(names))
    logger.info("Saved %d images in %s", len(probe), args.out_dir)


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
