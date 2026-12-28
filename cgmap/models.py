"""Build the FaceX-Zoo encoders used with CGMAP and load their weights."""

from collections.abc import Mapping
from pathlib import Path

import torch
from torch import nn

BACKBONES = ("ResNet152", "EfficientNet", "MobileFaceNet", "ResNet50", "HRNet", "GhostNet", "TF-NAS")
EMBEDDING_DIM = 512


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        requested = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type == "cpu":
        return device
    if device.type != "cuda" or (device.index or 0) >= torch.cuda.device_count():
        raise ValueError(f"Device is unavailable: {requested}. Choose cpu or an available CUDA device.")
    return device


def build_backbone(name: str) -> nn.Module:
    if name in ("ResNet152", "ResNet50"):
        from .backbones.resnet import Resnet

        depth, mode = (152, "ir_se") if name == "ResNet152" else (50, "ir")
        return Resnet(depth, 0.4, mode, EMBEDDING_DIM, 7, 7)
    if name == "EfficientNet":
        from .backbones.efficientnet import EfficientNet, efficientnet

        blocks, params = efficientnet(
            width_coefficient=1.0, depth_coefficient=1.0,
            dropout_rate=0.2, image_size=112,
        )
        return EfficientNet(7, 7, EMBEDDING_DIM, blocks, params)
    if name == "MobileFaceNet":
        from .backbones.mobilefacenet import MobileFaceNet

        return MobileFaceNet(EMBEDDING_DIM, 7, 7)
    if name == "GhostNet":
        from .backbones.ghostnet import GhostNet

        return GhostNet(1.0, 0.2, EMBEDDING_DIM, 7, 7)
    if name == "TF-NAS":
        from .backbones.tf_nas import TF_NAS_A

        return TF_NAS_A(7, 7, EMBEDDING_DIM, 0.2)
    if name == "HRNet":
        from .backbones.hrnet import HighResolutionNet

        stages = {}
        for index, modules, block, channels in (
            (1, 1, "BOTTLENECK", [64]),
            (2, 1, "BASIC", [18, 36]),
            (3, 4, "BASIC", [18, 36, 72]),
            (4, 3, "BASIC", [18, 36, 72, 144]),
        ):
            stages[f"STAGE{index}"] = {
                "NUM_MODULES": modules, "NUM_BRANCHES": len(channels), "BLOCK": block,
                "NUM_BLOCKS": [4] * len(channels), "NUM_CHANNELS": channels, "FUSE_METHOD": "SUM",
            }
        return HighResolutionNet({"MODEL": {"out_h": 7, "out_w": 7, "feat_dim": EMBEDDING_DIM, "EXTRA": stages}})
    raise ValueError(f"Unknown backbone {name!r}. Choose from {', '.join(BACKBONES)}.")


def load_backbone(name: str, checkpoint_path: Path, device: torch.device) -> nn.Module:
    model = build_backbone(name)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, Mapping):
        raise ValueError(f"Expected a state dictionary in {checkpoint_path}.")
    state = checkpoint.get("state_dict", checkpoint)
    if not isinstance(state, Mapping):
        raise ValueError(f"Expected a state dictionary in {checkpoint_path}.")

    expected = model.state_dict()
    for prefix in ("backbone.", "module.backbone.", "module.", ""):
        weights = {key.removeprefix(prefix): value for key, value in state.items()
                   if isinstance(key, str) and key.startswith(prefix)}
        if expected.keys() <= weights.keys():
            try:
                model.load_state_dict({key: weights[key] for key in expected}, strict=True)
            except (RuntimeError, TypeError) as exc:
                raise ValueError(f"Incompatible {name} checkpoint {checkpoint_path}: {exc}") from exc
            return model.requires_grad_(False).eval().to(device)

    raise ValueError(f"{checkpoint_path} is missing {name} backbone parameters.")
