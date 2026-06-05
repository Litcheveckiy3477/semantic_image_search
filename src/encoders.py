"""Shared image-encoding utilities for the three retrieval models.

Used by notebook 07 (search demo) and the Streamlit app so that an arbitrary
image is embedded with exactly the same recipe as the gallery vectors built in
notebooks 02 and 05:

- baseline  : frozen ImageNet ResNet50 (classification FC -> Identity), 2048-d
- finetuned : CE-finetuned ResNet50  (classification FC -> Identity), 2048-d
- metric    : MetricNet (backbone + 256-d projection head, L2-normalized)

Every encoder's output is L2-normalized, so cosine similarity equals a dot
product and matches the Qdrant cosine collections.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models
from torchvision.models import ResNet50_Weights


class MetricNet(nn.Module):
    """ResNet50 backbone + projection head with L2-normalized output.

    Architecture matches notebooks 04/05 so the saved state_dict loads with
    strict=True.
    """

    def __init__(self, embed_dim: int = 256) -> None:
        super().__init__()
        backbone = models.resnet50(weights=None)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.head = nn.Sequential(
            nn.Linear(2048, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.backbone(x)
        emb = self.head(feats).float()
        return F.normalize(emb, p=2, dim=1)


def _resolve(project_root: str | Path, path: str | Path) -> Path:
    path = Path(path)
    return path if path.is_absolute() else Path(project_root) / path


def load_encoder(
    model_key: str,
    config: dict[str, Any],
    device: torch.device,
    project_root: str | Path,
) -> nn.Module:
    """Build a frozen, eval-mode encoder for ``model_key`` from ``config``.

    A null ``checkpoint`` (the baseline) loads pretrained ImageNet weights. For
    a checkpoint, the architecture is inferred from its contents: a projection
    head (or an ``embed_dim`` entry) means a MetricNet, otherwise a plain
    ResNet50 backbone with the classification FC stripped.
    """
    model_cfg = config["models"][model_key]
    checkpoint = model_cfg.get("checkpoint")

    if checkpoint is None:
        model: nn.Module = models.resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        model.fc = nn.Identity()
    else:
        ckpt = torch.load(_resolve(project_root, checkpoint), map_location=device, weights_only=False)
        state = ckpt["model_state_dict"]
        is_metric = "embed_dim" in ckpt or any(k.startswith("head.") for k in state)
        if is_metric:
            model = MetricNet(embed_dim=int(ckpt.get("embed_dim", 256)))
            model.load_state_dict(state)
        else:
            num_classes = int(ckpt.get("num_classes", state["fc.weight"].shape[0]))
            model = models.resnet50(weights=None)
            model.fc = nn.Linear(2048, num_classes)
            model.load_state_dict(state)
            model.fc = nn.Identity()

    model = model.to(device).eval()
    for param in model.parameters():
        param.requires_grad_(False)
    return model


@torch.inference_mode()
def encode_image(
    model: nn.Module,
    image: Any,
    transform: Any,
    device: torch.device,
) -> np.ndarray:
    """Embed one PIL image into an L2-normalized float32 vector.

    Mirrors the gallery-extraction recipe (bf16 autocast, L2-normalize). Works
    for all three encoders: the baseline/finetuned backbones emit a raw 2048-d
    feature that is normalized here, while MetricNet already normalizes (a
    second normalize is a harmless no-op).
    """
    x = transform(image).unsqueeze(0).to(device)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16):
        features = model(x)
    features = F.normalize(features.float(), p=2, dim=1)
    return features.squeeze(0).cpu().numpy().astype(np.float32)
