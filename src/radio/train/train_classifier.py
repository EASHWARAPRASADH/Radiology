"""Train the multi-label classifier (stage 3 of the training strategy) and dump predictions/features
for calibration, OOD fitting and evaluation.

Run directory layout (runs/<run_name>/):
    config.yaml, model.pt, model_config.json, history.json,
    preds_{val,test}.npz  (logits, y, mask, patient_id, feats),
    feats_train.npz       (in-distribution features for the OOD gate)
"""

from __future__ import annotations

import json
import math
import random
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

from radio.data.nih import NIHDataset, load_nih
from radio.models.classifier import ClassifierConfig, build_classifier
from radio.train.losses import masked_asl, masked_bce


@dataclass
class DataCfg:
    dataset_ids: list[str] = field(default_factory=lambda: ["nih_cxr14"])
    csv: str = "data/nih/Data_Entry_2017.csv"
    images: str = "data/nih/images"
    split_dir: str | None = "data/nih"
    max_images: int | None = None
    max_nih_train: int | None = None
    val_frac: float = 0.1
    test_frac: float = 0.2
    # Optional radiologist-labelled ChestX-Det train images mixed in (data/mixed.py)
    chestx_det_root: str | None = None
    chestx_det_matches: str | None = "data/chestx_det/nih_matches.json"
    chestx_det_val_frac: float = 0.15
    calibration_policy: str = "radiologist_where_available"


@dataclass
class ModelCfg:
    encoder: str = "vit_small_patch14_dinov2.lvd142m"
    pretrained: bool = True
    img_size: int = 448
    dropout: float = 0.1
    pool: str = "mean"


@dataclass
class OptimCfg:
    epochs: int = 5
    batch_size: int = 32
    lr_head: float = 1e-3
    lr_encoder: float = 2e-5
    weight_decay: float = 0.05
    warmup_frac: float = 0.05
    loss: str = "bce"  # bce | asl
    asl_gamma_neg: float = 3.0
    asl_gamma_pos: float = 0.0
    asl_clip: float = 0.05
    chestx_det_weight: float = 1.0
    max_images_per_patient: int | None = None
    ema_decay: float = 0.0
    init_from: str | None = None
    num_workers: int = 4
    amp: bool = True
    device: str = "auto"
    seed: int = 0
    max_ood_train_feats: int = 5000


@dataclass
class TrainConfig:
    run_name: str = "nih_dinov2s"
    out_dir: str = "runs"
    purpose: str = "research"  # research | product (product enforces the licence gate)
    data: DataCfg = field(default_factory=DataCfg)
    model: ModelCfg = field(default_factory=ModelCfg)
    optim: OptimCfg = field(default_factory=OptimCfg)

    @classmethod
    def from_yaml(cls, path: str | Path, overrides: dict | None = None) -> TrainConfig:
        raw = yaml.safe_load(Path(path).read_text()) or {}
        for k, v in (overrides or {}).items():
            sect, key = k.split(".", 1) if "." in k else (None, k)
            (raw.setdefault(sect, {}) if sect else raw)[key] = v
        return cls(run_name=raw.get("run_name", cls.run_name), out_dir=raw.get("out_dir", "runs"),
                   purpose=raw.get("purpose", "research"),
                   data=DataCfg(**raw.get("data", {})), model=ModelCfg(**raw.get("model", {})),
                   optim=OptimCfg(**raw.get("optim", {})))


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _seed(s: int) -> None:
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def _mean_auroc(y: np.ndarray, p: np.ndarray, mask: np.ndarray | None = None) -> float:
    vals = []
    for j in range(y.shape[1]):
        m = mask[:, j] > 0 if mask is not None else slice(None)
        yj, pj = y[m, j], p[m, j]
        if 0 < yj.sum() < len(yj):
            vals.append(roc_auc_score(yj, pj))
    return float(np.mean(vals)) if vals else float("nan")


@torch.no_grad()
def predict(model, loader, device, amp: bool) -> dict[str, np.ndarray]:
    model.eval()
    logits, feats, ys, masks, idx = [], [], [], [], []
    for x, y, m, i in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp and device.type != "cpu"):
            lo, fe = model(x)
        logits.append(lo.float().cpu().numpy())
        feats.append(fe.float().cpu().numpy())
        ys.append(y.numpy())
        masks.append(m.numpy())
        idx.append(i.numpy())
    return {"logits": np.concatenate(logits), "feats": np.concatenate(feats), "y": np.concatenate(ys),
            "mask": np.concatenate(masks), "idx": np.concatenate(idx)}


def _log_mlflow(cfg: TrainConfig, lin: dict, history: list[dict], out: Path) -> None:
    try:
        import mlflow
    except ImportError:
        return
    mlflow.set_tracking_uri(f"file:{Path('mlruns').resolve()}")
    with mlflow.start_run(run_name=cfg.run_name):
        mlflow.set_tags({"purpose": lin["purpose"], "research_only": str(lin["research_only"]).lower(),
                         "datasets": ",".join(d["dataset_id"] for d in lin["datasets"]),
                         "weights_init": lin["weights_init"]["weights_id"]})
        mlflow.log_params({"encoder": cfg.model.encoder, "img_size": cfg.model.img_size,
                           "epochs": cfg.optim.epochs, "max_images": cfg.data.max_images})
        for h in history:
            mlflow.log_metric("val_mean_auroc", h["val_mean_auroc"], step=h["epoch"])
        mlflow.log_artifacts(str(out), artifact_path="run", )


def train(cfg: TrainConfig) -> Path:
    from radio.data.registry import lineage, weights_id_for

    lin = lineage(cfg.data.dataset_ids, weights_id_for(cfg.model.encoder, cfg.model.pretrained), cfg.purpose)
    _seed(cfg.optim.seed)
    device = pick_device(cfg.optim.device)
    out = Path(cfg.out_dir) / cfg.run_name
    out.mkdir(parents=True, exist_ok=True)
    (out / "lineage.json").write_text(json.dumps(lin, indent=2))
    # Written first so a live monitor (radio monitor) knows the planned number of epochs.
    (out / "config.yaml").write_text(yaml.safe_dump({"run_name": cfg.run_name, "out_dir": cfg.out_dir,
                                                     "purpose": cfg.purpose,
                                                     "data": vars(cfg.data), "model": vars(cfg.model),
                                                     "optim": vars(cfg.optim)}))

    splits = load_nih(cfg.data.csv, cfg.data.images, split_dir=cfg.data.split_dir, val_frac=cfg.data.val_frac,
                      test_frac=cfg.data.test_frac, max_images=cfg.data.max_images, seed=cfg.optim.seed)
    if cfg.data.chestx_det_root:
        from radio.data.mixed import load_mixed, positives_per_concept

        splits = load_mixed(splits, cfg.data.chestx_det_root, cfg.data.chestx_det_matches,
                            val_frac=cfg.data.chestx_det_val_frac, calibration_policy=cfg.data.calibration_policy)
        print(f"[data] mixed: {splits.info}")
        print(f"[data] calibration positives: {positives_per_concept(splits.val, splits.labels)}")

    o = cfg.optim
    train_df = splits.train.copy()
    if o.max_images_per_patient and "source" in train_df.columns:
        nih_part = train_df[train_df["source"] == "nih"].sample(frac=1.0, random_state=o.seed)
        nih_part = nih_part.groupby("patient_id", group_keys=False).head(o.max_images_per_patient)
        other_part = train_df[train_df["source"] != "nih"]
        if cfg.data.max_nih_train and len(nih_part) > cfg.data.max_nih_train:
            nih_part = nih_part.iloc[: cfg.data.max_nih_train]
        train_df = pd.concat([nih_part, other_part], ignore_index=True)
    elif o.max_images_per_patient:
        train_df = train_df.sample(frac=1.0, random_state=o.seed).groupby("patient_id", group_keys=False).head(
            o.max_images_per_patient
        )
    if "source" in train_df.columns and o.chestx_det_weight != 1.0:
        train_df["weight"] = np.where(train_df["source"] == "chestx_det", o.chestx_det_weight, 1.0)
    else:
        train_df["weight"] = 1.0
    splits.train = train_df.reset_index(drop=True)

    labels = splits.labels
    print(f"[data] train={len(splits.train)} val={len(splits.val)} test={len(splits.test)} "
          f"patients(train)={splits.train.patient_id.nunique()} device={device}")
    assert not (set(splits.train.patient_id) & set(splits.test.patient_id)), "patient leakage train/test"
    assert not (set(splits.train.patient_id) & set(splits.val.patient_id)), "patient leakage train/val"

    mcfg = ClassifierConfig(encoder=cfg.model.encoder, pretrained=cfg.model.pretrained, img_size=cfg.model.img_size,
                            labels=tuple(labels), dropout=cfg.model.dropout, pool=cfg.model.pool)
    model = build_classifier(mcfg).to(device)
    if o.init_from:
        model.load_state_dict(torch.load(o.init_from, map_location=device))
        print(f"[init] loaded weights from {o.init_from}")

    dl_kw = dict(batch_size=o.batch_size, num_workers=o.num_workers, persistent_workers=o.num_workers > 0)
    tr = DataLoader(NIHDataset(splits.train, labels, mcfg.img_size, augment=True, return_weight=True),
                    shuffle=True, drop_last=True, **dl_kw)
    va = DataLoader(NIHDataset(splits.val, labels, mcfg.img_size), shuffle=False, **dl_kw)
    te = DataLoader(NIHDataset(splits.test, labels, mcfg.img_size), shuffle=False, **dl_kw)

    params = [
        {"params": model.encoder.parameters(), "lr": o.lr_encoder},
        {"params": model.head.parameters(), "lr": o.lr_head},
    ]
    opt = torch.optim.AdamW(params, weight_decay=o.weight_decay)
    total = max(1, o.epochs * len(tr))
    warm = max(1, int(o.warmup_frac * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, total - warm)))
    )
    amp = o.amp and device.type != "cpu"
    ema_state = {k: v.detach().clone() for k, v in model.state_dict().items()} if o.ema_decay > 0 else None

    history, best = [], -1.0
    step = 0
    for epoch in range(o.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for x, y, m, w, _ in tr:
            x, y, m, w = x.to(device, non_blocking=True), y.to(device), m.to(device), w.to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
                logits, _ = model(x)
            if o.loss == "asl":
                loss = masked_asl(logits.float(), y, m, gamma_neg=o.asl_gamma_neg, gamma_pos=o.asl_gamma_pos,
                                  clip=o.asl_clip, sample_weight=w)
            else:
                loss = masked_bce(logits.float(), y, m, sample_weight=w)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            if ema_state is not None:
                with torch.no_grad():
                    cur = model.state_dict()
                    for k, v in ema_state.items():
                        if v.is_floating_point():
                            v.mul_(o.ema_decay).add_(cur[k].detach(), alpha=1.0 - o.ema_decay)
                        else:
                            v.copy_(cur[k])
            run_loss += loss.item()
            step += 1
            if step % 20 == 0:
                print(f"  epoch {epoch} step {step}/{total} loss {loss.item():.4f}", flush=True)
        if ema_state is not None:
            raw_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            model.load_state_dict(ema_state)
        pv = predict(model, va, device, amp)
        auroc = _mean_auroc(pv["y"], 1 / (1 + np.exp(-pv["logits"])), mask=pv["mask"])
        rec = {"epoch": epoch, "train_loss": run_loss / max(1, len(tr)), "val_mean_auroc": auroc,
               "seconds": round(time.time() - t0, 1)}
        history.append(rec)
        print(f"[epoch {epoch}] {rec}", flush=True)
        if not np.isnan(auroc) and auroc > best or best < 0:
            best = auroc
            torch.save(model.state_dict(), out / "model.pt")
        if ema_state is not None:
            model.load_state_dict(raw_state)

    model.load_state_dict(torch.load(out / "model.pt", map_location=device))
    (out / "model_config.json").write_text(json.dumps(mcfg.to_dict(), indent=2))
    (out / "history.json").write_text(json.dumps(history, indent=2))

    for name, loader, frame in (("val", va, splits.val), ("test", te, splits.test)):
        p = predict(model, loader, device, amp)
        np.savez(out / f"preds_{name}.npz", **p, patient_id=frame["patient_id"].to_numpy()[p["idx"]],
                 image=frame["image"].to_numpy()[p["idx"]], labels=np.array(labels))
    n_ood = min(len(splits.train), o.max_ood_train_feats)
    ood_idx = np.random.default_rng(o.seed).choice(len(splits.train), n_ood, replace=False).tolist()
    sub = Subset(NIHDataset(splits.train, labels, mcfg.img_size), ood_idx)
    ptr = predict(model, DataLoader(sub, shuffle=False, **dl_kw), device, amp)
    np.savez(out / "feats_train.npz", feats=ptr["feats"])
    _log_mlflow(cfg, lin, history, out)
    print(f"[done] best val mean AUROC={best:.4f} research_only={lin['research_only']} -> {out}")
    return out
