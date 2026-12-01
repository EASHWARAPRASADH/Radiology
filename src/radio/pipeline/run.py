"""End-to-end analysis pipeline (stages 1-11) with explicit abstention paths.

    ingest/validate -> quality gate -> preprocess -> encoder+classifier (+activation maps)
    -> OOD gate -> calibration -> tri-state decisions -> normalisation to IR -> critical flags
    -> grounded draft report -> consistency check -> audit
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from radio.audit.log import AuditLog
from radio.calibrate.conformal import decide
from radio.ingest.dicom import LoadedImage, UnsupportedInput, load_image
from radio.ontology.cxr import CONCEPTS
from radio.pipeline.bundle import ModelBundle
from radio.preprocess.transforms import Letterbox, prepare
from radio.qc.quality import QualityConfig, assess_quality
from radio.report.generator import GENERATOR_ID, generate_report
from radio.schema.findings import (
    Abstention,
    AnalysisResult,
    BoundingBox,
    ClinicalContext,
    CriticalStatus,
    Finding,
    FindingStatus,
    ImageQuality,
    Laterality,
    Localization,
    LocalizationMethod,
    ModelEvidence,
    Provenance,
    QualityStatus,
    StudyInfo,
    UncertaintyStatus,
)


@dataclass
class AnalysisOutput:
    result: AnalysisResult
    heatmaps: dict[str, np.ndarray] = field(default_factory=dict)  # concept -> HxW in source coords [0,1]
    image: LoadedImage | None = None


def _study_info(img: LoadedImage | None) -> StudyInfo:
    if img is None:
        return StudyInfo(modality="unknown", anatomical_region="unknown", source_format="dicom")
    return StudyInfo(
        study_instance_uid=img.study_instance_uid, series_instance_uid=img.series_instance_uid,
        sop_instance_uid=img.sop_instance_uid, modality=img.modality, anatomical_region="chest",
        view_position=img.view_position, source_format=img.source_format,  # type: ignore[arg-type]
        image_rows=img.shape[0], image_columns=img.shape[1],
    )


def _not_assessed_all(reason: str) -> list[Finding]:
    return [Finding(code=k, display=c.display, status=FindingStatus.not_assessed, provenance=Provenance.model_inferred,
                    not_assessed_reason=reason) for k, c in CONCEPTS.items()]


def _bbox_from_map(m: np.ndarray, lb: Letterbox, rel: float = 0.5) -> tuple[BoundingBox | None, np.ndarray]:
    """Upsample a token-grid map to input size, crop padding, threshold, map bbox to source pixels."""
    t = torch.from_numpy(m)[None, None].float()
    up = F.interpolate(t, size=(lb.size, lb.size), mode="bilinear", align_corners=False)[0, 0].numpy()
    h_in, w_in = round(lb.src_h * lb.scale), round(lb.src_w * lb.scale)
    crop = up[lb.pad_y : lb.pad_y + h_in, lb.pad_x : lb.pad_x + w_in]
    pos = np.clip(crop, 0, None)
    norm = pos / pos.max() if pos.max() > 0 else pos
    if pos.max() <= 0:
        return None, norm
    ys, xs = np.nonzero(pos >= rel * pos.max())
    x0, y0 = lb.to_source(xs.min() + lb.pad_x, ys.min() + lb.pad_y)
    x1, y1 = lb.to_source(xs.max() + 1 + lb.pad_x, ys.max() + 1 + lb.pad_y)
    if x1 <= x0 or y1 <= y0:
        return None, norm
    return BoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1), norm


def _box_region(x0: float, y0: float, x1: float, y1: float, shape: tuple[int, int] | None) -> str | None:
    """Coarse anatomical zone from box centroid in PA/AP radiograph coordinates (patient right = image left)."""
    if not shape or shape[0] <= 0 or shape[1] <= 0:
        return None
    h, w = shape
    cx, cy = 0.5 * (x0 + x1) / w, 0.5 * (y0 + y1) / h
    side = "right" if cx < 0.45 else "left" if cx > 0.55 else "central"
    vert = "upper" if cy < 0.36 else "lower" if cy > 0.64 else "mid"
    return f"{side} {vert} zone"


def _infer_laterality(code: str, validated_boxes: list[Localization], shape: tuple[int, int]) -> Laterality:
    if not CONCEPTS[code].laterality_applicable or not validated_boxes:
        return Laterality.unknown
    _, w = shape
    if w <= 0:
        return Laterality.unknown
    sides: set[str] = set()
    for b in validated_boxes:
        if b.bbox is None:
            continue
        cx = 0.5 * (b.bbox.x_min + b.bbox.x_max) / w
        if cx < 0.45:
            sides.add("right")
        elif cx > 0.55:
            sides.add("left")
    if sides == {"left", "right"}:
        return Laterality.bilateral
    if sides == {"left"}:
        return Laterality.left
    if sides == {"right"}:
        return Laterality.right
    return Laterality.unknown


def merge_detections(
    dets,
    detector,
    *,
    image_shape: tuple[int, int] | None = None,
    min_unvalidated_score: float = 0.15,
) -> dict[str, list[Localization]]:
    """Fuse overlapping boxes via WBF, filter by operating point (and min score for unvalidated boxes),
    and attach coarse anatomical zone labels."""
    from radio.eval.wbf import fuse_detections

    fused = fuse_detections([list(dets)], iou_thr=0.55)
    out: dict[str, list[Localization]] = {}
    for d in sorted(fused, key=lambda d: -d.score):
        op = detector.operating_points.get(d.concept)
        if op is None:
            continue
        thr = op.box_score_threshold if op.validated else max(op.box_score_threshold, min_unvalidated_score)
        if d.score < thr:
            continue
        x0, y0, x1, y1 = d.box_xyxy
        if x1 <= x0 or y1 <= y0:
            continue
        out.setdefault(d.concept, []).append(Localization(
            method=LocalizationMethod.detector,
            bbox=BoundingBox(x_min=max(0.0, x0), y_min=max(0.0, y0), x_max=x1, y_max=y1),
            region=_box_region(x0, y0, x1, y1, image_shape),
            score=float(min(max(d.score, 0.0), 1.0)),
            validated=op.validated,
        ))
    return out


GLOBAL_FINDINGS = {"cardiomegaly", "emphysema", "edema"}  # not expected to have a focal box


class AnalysisPipeline:
    def __init__(self, bundle: ModelBundle, device: torch.device | str = "cpu",
                 quality_cfg: QualityConfig = QualityConfig(), audit: AuditLog | None = None, detector=None):
        self.bundle = bundle
        self.device = torch.device(device)
        self.quality_cfg = quality_cfg
        self.audit = audit
        self.detector = detector  # radio.models.detector.DetectorBundle | None

    def _versions(self) -> dict[str, str]:
        v = {self.bundle.model_id: self.bundle.model_version, "report_generator": GENERATOR_ID,
             "pipeline": "radio.pipeline-v0.3"}
        if self.detector is not None:
            v[self.detector.model_id] = self.detector.version
        return v

    def _detector_evidence(self, code: str, validated_boxes: list[Localization],
                           det_raw: dict[str, float]) -> ModelEvidence:
        op = self.detector.operating_points[code]
        top = validated_boxes[0].score or 0.0
        return ModelEvidence(model_id=self.detector.model_id, model_version=self.detector.version,
                             raw_probability=min(det_raw.get(code, top), 1.0), calibrated_probability=min(top, 1.0),
                             threshold_absent=min(op.box_score_threshold, 1.0),
                             threshold_present=min(op.box_score_threshold, 1.0))

    def _abstain(self, img: LoadedImage | None, quality: ImageQuality, reason: str, detail: str | None,
                 ctx: ClinicalContext) -> AnalysisOutput:
        result = AnalysisResult(
            study=_study_info(img), clinical_context=ctx, image_quality=quality,
            findings=_not_assessed_all(f"abstained:{reason}"), critical_status=CriticalStatus.not_assessed,
            uncertainty_status=UncertaintyStatus.high, abstention=Abstention(reason=reason, detail=detail),
            model_versions=self._versions(),
        )
        self._log("analysis_abstained", result)
        return AnalysisOutput(result=result, image=img)

    def _log(self, event: str, result: AnalysisResult) -> None:
        if self.audit is not None:
            self.audit.append(event, actor="system:pipeline", subject=result.result_id,
                              payload=result.model_dump(mode="json"))

    def analyze(self, path: str | Path | None = None, *, image: LoadedImage | None = None,
                context: ClinicalContext | None = None, view_position: str | None = None) -> AnalysisOutput:
        ctx = context or ClinicalContext()
        not_q = ImageQuality(status=QualityStatus.not_assessed)
        # 1. ingest + validate
        if image is None:
            try:
                image = load_image(path, view_position=view_position)  # type: ignore[arg-type]
            except UnsupportedInput as e:
                return self._abstain(None, not_q, e.reason, e.detail, ctx)
        # 2. classical quality gate
        quality = assess_quality(image, self.quality_cfg)
        if quality.status == QualityStatus.non_diagnostic:
            return self._abstain(image, quality, "non_diagnostic_quality", ", ".join(quality.issues), ctx)
        # 3-5. preprocess + model
        x, lb = prepare(image.pixels, self.bundle.config.img_size)
        with torch.no_grad():
            logits, feats, maps = self.bundle.model.forward_with_maps(x[None].to(self.device))
        logits_np = logits[0].float().cpu().numpy()
        feats_np = feats[0].float().cpu().numpy()
        maps_np = maps[0].float().cpu().numpy()
        # 4b. OOD gate on embeddings
        score = float(self.bundle.ood.score(feats_np)[0])
        quality = quality.model_copy(update={"ood_score": score, "ood_threshold": self.bundle.ood.threshold,
                                             "out_of_distribution": score > self.bundle.ood.threshold})
        if quality.out_of_distribution:
            return self._abstain(image, quality, "out_of_distribution",
                                 f"mahalanobis={score:.2f} > {self.bundle.ood.threshold:.2f}", ctx)
        # 6b. detector (Phase 2): boxes at per-class operating points
        det_locs: dict[str, list[Localization]] = {}
        det_valid: set[str] = set()
        det_raw: dict[str, float] = {}
        if self.detector is not None:
            dets = self.detector.detect(image.pixels)
            det_locs = merge_detections(dets, self.detector, image_shape=image.shape)
            det_valid = self.detector.validated_concepts()
            for d in dets:
                det_raw[d.concept] = max(det_raw.get(d.concept, 0.0), d.score)
        # 7. calibration + tri-state decisions; 8-9. normalise to IR
        findings: list[Finding] = []
        heatmaps: dict[str, np.ndarray] = {}
        labels = self.bundle.labels
        for j, th in enumerate(self.bundle.thresholds):
            code = labels[j]
            c = CONCEPTS[code]
            raw_p = float(1 / (1 + np.exp(-logits_np[j])))
            cal_p = float(1 / (1 + np.exp(-(logits_np[j] / th.temperature + getattr(th, "bias", 0.0)))))
            status = decide(cal_p, th)
            if status == FindingStatus.not_assessed:
                validated_boxes = [b for b in det_locs.get(code, []) if b.validated]
                if code in det_valid and validated_boxes:
                    # The classifier cannot assess this concept, but a gated detector boxed it. Report the box
                    # for review, never as present: the detector gate measures sensitivity, not precision.
                    findings.append(Finding(
                        code=code, display=c.display, status=FindingStatus.uncertain,
                        provenance=Provenance.image_observed, localizations=det_locs[code],
                        uncertainty_reasons=["classifier_not_calibrated_for_concept",
                                             "validated_detector_found_lesion"],
                        evidence=self._detector_evidence(code, validated_boxes, det_raw),
                        critical=c.critical_candidate))
                    continue
                findings.append(Finding(code=code, display=c.display, status=status,
                                        provenance=Provenance.model_inferred,
                                        not_assessed_reason="insufficient_validation_data"))
                continue
            reasons: list[str] = []
            if status == FindingStatus.uncertain:
                reasons.append("calibrated_probability_between_thresholds")
            if code == "cardiomegaly" and image.view_position == "AP" and status == FindingStatus.present:
                status, reasons = FindingStatus.uncertain, [*reasons, "ap_projection_magnifies_cardiac_silhouette"]
            if quality.status == QualityStatus.limited and status == FindingStatus.uncertain:
                reasons.append("limited_image_quality")
            # Detector fusion (rules in 06-recommended-architecture.md, stages 7-8).
            boxes = det_locs.get(code, [])
            validated_boxes = [b for b in boxes if b.validated]
            if code in det_valid:
                if status == FindingStatus.absent and validated_boxes:
                    status = FindingStatus.uncertain
                    reasons.append("validated_detector_found_lesion_classifier_negative")
                elif (status == FindingStatus.present and not validated_boxes and code not in GLOBAL_FINDINGS):
                    status = FindingStatus.uncertain
                    reasons.append("no_validated_localisation_for_focal_finding")
            locs: list[Localization] = []
            if status in (FindingStatus.present, FindingStatus.uncertain):
                locs.extend(boxes)
                bbox, hm = _bbox_from_map(maps_np[j], lb)
                heatmaps[code] = hm
                if bbox is not None:
                    locs.append(Localization(method=LocalizationMethod.activation_map, bbox=bbox,
                                             heatmap_uri=f"heatmap:{code}", validated=False))
            observed = bool(validated_boxes) and status in (FindingStatus.present, FindingStatus.uncertain)
            lat = _infer_laterality(code, validated_boxes, image.shape) if observed else Laterality.unknown
            findings.append(Finding(
                code=code, display=c.display, status=status,
                provenance=Provenance.image_observed if observed else Provenance.model_inferred,
                laterality=lat, localizations=locs, uncertainty_reasons=reasons,
                evidence=ModelEvidence(model_id=self.bundle.model_id, model_version=self.bundle.model_version,
                                       raw_probability=raw_p, calibrated_probability=cal_p,
                                       threshold_absent=min(th.t_absent, 1.0),
                                       threshold_present=min(th.t_present, 1.0)),
                critical=c.critical_candidate and status in (FindingStatus.present, FindingStatus.uncertain),
            ))
        for k, c in CONCEPTS.items():
            if k in labels:
                continue
            validated_boxes = [b for b in det_locs.get(k, []) if b.validated]
            if k in det_valid and validated_boxes:
                # Detector-only concept with a validated box: present, directly observed.
                findings.append(Finding(
                    code=k, display=c.display, status=FindingStatus.present, provenance=Provenance.image_observed,
                    localizations=det_locs[k], evidence=self._detector_evidence(k, validated_boxes, det_raw),
                    critical=c.critical_candidate,
                ))
                continue
            reason = ("detector_negative_not_validated_to_rule_out" if k in det_valid
                      else "detector_not_validated" if self.detector is not None and k in self.detector.concepts
                      else "not_in_model_label_space")
            findings.append(Finding(code=k, display=c.display, status=FindingStatus.not_assessed,
                                    provenance=Provenance.model_inferred, not_assessed_reason=reason))
        # 10. critical / uncertainty roll-up
        critical = CriticalStatus.suspected if any(f.critical for f in findings) else CriticalStatus.none_detected
        elevated = quality.status == QualityStatus.limited or any(f.status == FindingStatus.uncertain for f in findings)
        result = AnalysisResult(
            study=_study_info(image), clinical_context=ctx, image_quality=quality, findings=findings,
            critical_status=critical,
            uncertainty_status=UncertaintyStatus.elevated if elevated else UncertaintyStatus.low,
            model_versions=self._versions(),
        )
        # 11-12. grounded report + consistency check
        report = generate_report(result)
        result = result.model_copy(update={
            "report": report,
            "impression": [s.text for s in report.impression],
        })
        result = AnalysisResult.model_validate(result.model_dump())
        self._log("analysis_created", result)
        return AnalysisOutput(result=result, heatmaps=heatmaps, image=image)
