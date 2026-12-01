"""Multi-label CXR classifier on a timm encoder (default: DINOv2 ViT-S/14, Apache-2.0).

The head is linear on mean-pooled patch tokens, so per-class activation maps are exact decompositions
of the logit: logit_c = mean_i(w_c . t_i) + b_c. Maps are returned as *coarse, unvalidated*
localization (saliency maps are known to under-perform expert localization on CXR; see literature
review) - they are never labelled ``image_observed`` without a validated detector.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import torch
from torch import nn

from radio.models.encoder import create_encoder


@dataclass
class ClassifierConfig:
    encoder: str = "vit_small_patch14_dinov2.lvd142m"
    pretrained: bool = True
    img_size: int = 448
    labels: tuple[str, ...] = ()
    dropout: float = 0.1
    pool: str = "mean"  # "mean" | "cls_mean_lse"

    def to_dict(self) -> dict:
        d = asdict(self)
        d["labels"] = list(self.labels)
        return d


def _lse_pool(t: torch.Tensor, beta: float = 3.0) -> torch.Tensor:
    """Log-Sum-Exp spatial pooling: preserves focal lesion peaks better than flat mean."""
    return (torch.logsumexp(beta * t, dim=1) - math.log(max(1, t.shape[1]))) / beta


class CXRClassifier(nn.Module):
    def __init__(self, cfg: ClassifierConfig):
        super().__init__()
        self.cfg = cfg
        if cfg.pool not in ("mean", "cls_mean_lse"):
            raise ValueError(f"unsupported pool {cfg.pool!r}")
        self.encoder = create_encoder(cfg.encoder, pretrained=cfg.pretrained, img_size=cfg.img_size)
        self.num_features = self.encoder.num_features
        self.drop = nn.Dropout(cfg.dropout)
        in_dim = self.num_features * 3 if cfg.pool == "cls_mean_lse" else self.num_features
        self.head = nn.Linear(in_dim, len(cfg.labels))

    def _features_and_patches(self, x: torch.Tensor) -> tuple[torch.Tensor | None, torch.Tensor, tuple[int, int]]:
        f = self.encoder.forward_features(x)
        if f.ndim == 4:  # CNN: B,C,H,W
            _, _, h, w = f.shape
            t = f.flatten(2).transpose(1, 2)
            return None, t, (h, w)
        n_pre = getattr(self.encoder, "num_prefix_tokens", 1)
        cls_tok = f[:, 0] if n_pre > 0 else f[:, 1:].mean(1)
        t = f[:, n_pre:]
        g = math.isqrt(t.shape[1])
        return cls_tok, t, (g, t.shape[1] // g)

    def tokens(self, x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
        _, t, hw = self._features_and_patches(x)
        return t, hw

    def _pool(self, cls_tok: torch.Tensor | None, t: torch.Tensor) -> torch.Tensor:
        mean_tok = t.mean(1)
        if self.cfg.pool == "cls_mean_lse":
            cls_feat = mean_tok if cls_tok is None else cls_tok
            return torch.cat([cls_feat, mean_tok, _lse_pool(t)], dim=-1)
        return mean_tok

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        cls_tok, t, _ = self._features_and_patches(x)
        pooled = self._pool(cls_tok, t)
        return self.head(self.drop(pooled)), pooled

    @torch.no_grad()
    def forward_with_maps(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns logits [B,L], pooled features [B,D], activation maps [B,L,h,w]."""
        cls_tok, t, (h, w) = self._features_and_patches(x)
        pooled = self._pool(cls_tok, t)
        logits = self.head(pooled)
        if self.cfg.pool == "cls_mean_lse":
            d = self.num_features
            w_patch = self.head.weight[:, d : 2 * d] + self.head.weight[:, 2 * d : 3 * d]
        else:
            w_patch = self.head.weight
        maps = (t @ w_patch.T).transpose(1, 2).reshape(t.shape[0], -1, h, w)
        return logits, pooled, maps


def build_classifier(cfg: ClassifierConfig) -> CXRClassifier:
    if not cfg.labels:
        raise ValueError("ClassifierConfig.labels must be non-empty")
    return CXRClassifier(cfg)
