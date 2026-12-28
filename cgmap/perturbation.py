"""Target clustering and constrained CGMAP optimization."""

from dataclasses import dataclass
import logging

import numpy as np
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class TargetClusters:
    pca: PCA
    reduced_centers: torch.Tensor
    embedding_centers: torch.Tensor

    def farthest_center(self, source_embeddings: torch.Tensor) -> torch.Tensor:
        embeddings = _normalize_rows(source_embeddings.cpu().numpy())
        reduced = torch.as_tensor(self.pca.transform(embeddings), device=source_embeddings.device)
        distances = torch.linalg.vector_norm(self.reduced_centers - reduced.mean(dim=0), dim=1)
        return self.embedding_centers[distances.argmax()]


def _normalize_rows(features: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(features, axis=1, keepdims=True)
    return features / np.maximum(norms, np.finfo(features.dtype).tiny)


def _normalize_embeddings(features: torch.Tensor) -> torch.Tensor:
    norms = torch.linalg.norm(features, dim=1, keepdim=True)
    return features / norms.clamp_min(torch.finfo(features.dtype).tiny)


@torch.no_grad()
def cluster_targets(
    model: nn.Module, loader: DataLoader, device: torch.device, *,
    components: int, radius: float, min_samples: int, seed: int | None,
) -> TargetClusters:
    batches = []
    for images, _ in loader:
        embeddings = model(images.to(device, non_blocking=True))
        batches.append(embeddings.cpu().numpy())
    features = _normalize_rows(np.concatenate(batches, axis=0))

    limit = min(features.shape)
    if components > limit or len(features) < 2:
        raise ValueError(f"PCA needs at least two target images and at most {limit} components; "
                         f"got {components}. Add images or reduce pca_components in the experiment settings.")
    if not np.isfinite(features).all():
        raise ValueError("Target embeddings contain non-finite values. Check the model weights.")
    pca = PCA(n_components=components, random_state=seed)
    reduced = pca.fit_transform(features)
    labels = DBSCAN(eps=radius, min_samples=min_samples).fit_predict(reduced)
    cluster_ids = np.unique(labels[labels >= 0])
    if not cluster_ids.size:
        raise ValueError("DBSCAN found no target clusters. Check the target images, "
                         "dbscan_eps and dbscan_min_samples in the experiment settings.")

    masks = [labels == label for label in cluster_ids]
    logger.info("Found %d target clusters (%d noise samples); cluster sizes: %s",
                len(masks), int((labels == -1).sum()), [int(mask.sum()) for mask in masks])
    return TargetClusters(
        pca=pca,
        reduced_centers=torch.as_tensor(np.stack([reduced[mask].mean(0) for mask in masks]), device=device),
        embedding_centers=torch.as_tensor(np.stack([features[mask].mean(0) for mask in masks]), device=device),
    )


def perturb_batch(
    images: torch.Tensor, models: list[nn.Module], clusters: TargetClusters, *,
    iterations: int, epsilon: float, step_size: float,
) -> torch.Tensor:
    radius = epsilon * 2 / 255
    lower = (images - radius).clamp(-1, 1)
    upper = (images + radius).clamp(-1, 1)
    perturbed = images.detach()
    momentum = torch.zeros_like(images)

    with torch.no_grad():
        sources = [_normalize_embeddings(model(images)) for model in models]
        target = clusters.farthest_center(sources[0])

    for _ in range(iterations):
        perturbed.requires_grad_(True)
        embeddings = [_normalize_embeddings(model(perturbed)) for model in models]
        target_loss = 0
        source_loss = 0
        for features, source in zip(embeddings, sources, strict=True):
            target_loss += -F.cosine_similarity(features, target.expand_as(features)).mean()
            source_loss += F.cosine_similarity(features, source).mean()
        gradient, = torch.autograd.grad(target_loss + source_loss, perturbed)
        scale = gradient.abs().mean(dim=(1, 2, 3), keepdim=True)
        momentum.add_(gradient / scale.clamp_min(torch.finfo(gradient.dtype).tiny))
        perturbed = (perturbed.detach() - step_size * momentum.sign()).clamp(lower, upper)

    return perturbed
