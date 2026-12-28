"""Rank-weighted Linking Attack benchmark for labeled image lists."""

from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader


def subject_id(name: str) -> str:
    subject, separator, _ = name.partition("/")
    if not separator:
        raise ValueError(f"Evaluation lists require paths in subject/image format: {name}")
    return subject


@torch.inference_mode()
def extract_embeddings(model: nn.Module, loader: DataLoader, device: torch.device):
    for images, names in loader:
        features = model(images.to(device, non_blocking=True))
        embeddings = F.normalize(features, dim=1).cpu().numpy()
        if not np.isfinite(embeddings).all():
            raise ValueError("Evaluation embeddings contain non-finite values. Check the model weights.")
        yield embeddings, names


def score_linking(
    gallery: np.ndarray, gallery_subjects: list[str], probes: Iterable[tuple[np.ndarray, list[str]]],
    top_k: int,
) -> dict[str, int | float]:
    if not 0 < top_k <= len(gallery_subjects):
        raise ValueError(f"top_k must be positive and no larger than the gallery ({len(gallery_subjects)} images).")

    linked = defaultdict(dict)
    image_matches = 0
    image_count = 0
    for embeddings, names in probes:
        scores = embeddings @ gallery.T
        ranks = np.argsort(-scores, axis=1, kind="stable")[:, :top_k]
        for name, indices in zip(names, ranks, strict=True):
            subject = subject_id(name)
            image_count += 1
            image_matches += gallery_subjects[indices[0]] == subject
            totals = linked[subject]
            for rank, index in enumerate(indices):
                candidate = gallery_subjects[index]
                totals[candidate] = totals.get(candidate, 0) + top_k - rank

    if not linked:
        raise ValueError("The probe list must contain at least one image.")
    rank1_matches = rank5_matches = 0
    for subject, totals in linked.items():
        candidates = sorted(totals, key=totals.get, reverse=True)
        rank1_matches += candidates[0] == subject
        rank5_matches += subject in candidates[:5]

    subject_count = len(linked)
    return {
        "probe_images": image_count,
        "probe_identities": subject_count,
        "single_image_rank1_pct": image_matches / image_count * 100,
        "linking_rank1_pct": rank1_matches / subject_count * 100,
        "linking_rank5_pct": rank5_matches / subject_count * 100,
        "anonymization_success_pct": (subject_count - rank1_matches) / subject_count * 100,
        "top5_exclusion_pct": (subject_count - rank5_matches) / subject_count * 100,
    }
