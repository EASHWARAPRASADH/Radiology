"""Tests for R&D classifier pooling, sample-weighted losses, Platt scaling, and reg4 weights registry."""

from __future__ import annotations

import numpy as np
import torch

from radio.calibrate.conformal import fit_thresholds
from radio.calibrate.temperature import apply_temperature, fit_platt
from radio.data.registry import WEIGHTS, Verdict, lineage
from radio.models.classifier import ClassifierConfig, build_classifier
from radio.train.losses import masked_asl, masked_bce


def test_reg4_weights_registered_ok():
    for wid in ("vit_small_patch14_reg4_dinov2.lvd142m", "vit_base_patch14_reg4_dinov2.lvd142m"):
        assert wid in WEIGHTS
        assert WEIGHTS[wid].verdict == Verdict.ok
    lin = lineage(["nih_cxr14", "chestx_det"], "vit_small_patch14_reg4_dinov2.lvd142m", "product")
    assert lin["research_only"] is False


def test_cls_mean_lse_pooling_shapes():
    cfg = ClassifierConfig(
        encoder="vit_small_patch14_reg4_dinov2.lvd142m",
        pretrained=False,
        img_size=224,
        labels=("atelectasis", "nodule"),
        pool="cls_mean_lse",
    )
    m = build_classifier(cfg).eval()
    x = torch.randn(2, 3, 224, 224)
    logits, pooled = m(x)
    assert logits.shape == (2, 2)
    assert pooled.shape == (2, m.num_features * 3)
    lo2, po2, maps = m.forward_with_maps(x)
    assert torch.allclose(logits, lo2, atol=1e-5)
    assert torch.allclose(pooled, po2, atol=1e-5)
    assert maps.shape == (2, 2, 16, 16)


def test_sample_weighted_losses():
    logits = torch.tensor([[1.0, -1.0], [-1.0, 1.0]])
    y = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    mask = torch.ones_like(y)
    w = torch.tensor([4.0, 1.0])
    assert masked_bce(logits, y, mask, sample_weight=w) > 0
    assert masked_asl(logits, y, mask, sample_weight=w) > 0


def test_platt_and_min_present_prob():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=(200, 1)).astype(float)
    logits = (y * 2.5 - 2.0 + rng.normal(0, 0.5, size=(200, 1)))
    mask = np.ones_like(y)
    temps, biases = fit_platt(logits, y, mask)
    probs = apply_temperature(logits, temps, biases=biases)
    assert probs.shape == (200, 1)
    ths = fit_thresholds(probs, y, mask, ["x"], temps, biases=biases, min_positives=20, min_negatives=20,
                         min_present_prob=0.4)
    assert ths[0].validated is True
    assert ths[0].t_present >= 0.4


def test_wbf_and_box_geometry():
    from radio.eval.wbf import fuse_detections
    from radio.models.detector import Detection
    from radio.pipeline.run import _box_region, _infer_laterality
    from radio.schema.findings import BoundingBox, Laterality, Localization, LocalizationMethod

    d1 = [Detection("nodule", 0.8, (100, 100, 200, 200))]
    d2 = [Detection("nodule", 0.6, (104, 102, 202, 198)), Detection("mass", 0.4, (300, 300, 400, 400))]
    fused = fuse_detections([d1, d2], iou_thr=0.55)
    assert len(fused) == 2
    nod = next(d for d in fused if d.concept == "nodule")
    assert abs(nod.score - 0.7) < 1e-6  # (0.8 + 0.6) / 2
    mass = next(d for d in fused if d.concept == "mass")
    assert abs(mass.score - 0.2) < 1e-6  # 0.4 / 2 (single model)

    assert _box_region(50, 700, 200, 900, (1000, 1000)) == "right lower zone"
    loc_r = Localization(
        method=LocalizationMethod.detector,
        bbox=BoundingBox(x_min=50, y_min=700, x_max=200, y_max=900),
        validated=True,
    )
    assert _infer_laterality("pleural_effusion", [loc_r], (1000, 1000)) == Laterality.right
    assert _infer_laterality("cardiomegaly", [loc_r], (1000, 1000)) == Laterality.unknown
