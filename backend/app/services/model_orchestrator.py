"""
LungVision AI 3.1.2 — Model Orchestrator Service.

Discovers and executes all registered thoracic screening neural networks in the repository,
providing strict isolation between model runs so individual model exceptions never compromise
the remaining inference pipeline. Passes validated results to ConsensusEngine for
capability-driven disease consensus, honest screening state determination, and model-specific Grad-CAM.
"""

import base64
import io
import time
from typing import Any, Dict, List, Optional
import uuid
from PIL import Image

from backend.app.core.disease_catalog import (
    CATALOG_VERSION,
    get_explanation_catalogue_for_diseases,
)
from backend.app.core.logging import logger
from backend.app.core.model_registry import EXPECTED_6_DISEASES, resolve_model_configuration
from backend.app.inference.calibration import (
    PHASE7_BRIER_SCORES,
    PHASE7_VALIDATION_METRICS,
)
from backend.app.inference.gradcam import gradcam_generator
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.preprocessing import phase7_preprocessor
from backend.app.inference.quality_checker import quality_checker
from backend.app.schemas.xray import (
    OrchestratedModelResult,
    XRayOrchestrationResponse,
)
from backend.app.services.consensus_engine import CANONICAL_14_DISEASES, consensus_engine
from backend.app.services.model_loader import model_loader
from backend.app.services.preprocessing import preprocessor
from backend.app.services.xray_service import xray_service


# Standard registry of models to run in complete multi-model orchestration
ORCHESTRATED_MODEL_IDS: List[str] = [
    "lungvision_phase7_msd121_224_direct",
    "lungvision_phase10a_msd121_224_direct",
    "densenet121_nih_6disease",
    "original_resnet18",
    "blur_augmented_resnet18",
]

# Documented model-level validation & limitations metadata
MODEL_VALIDATION_METADATA: Dict[str, Dict[str, Any]] = {
    "lungvision_phase7_msd121_224_direct": {
        "calibration_status": "temperature_scaled_probabilities_available (thresholded on raw sigmoid)",
        "validation_metrics": {
            "cohort": "NIH ChestX-ray14 Stratified Validation (N=13,501)",
            "macro_auroc": 0.8197,
            "brier_scores": PHASE7_BRIER_SCORES,
            "per_disease": PHASE7_VALIDATION_METRICS,
        },
        "limitations": (
            "Trained on 224x224 NIH ChestX-ray14 radiographs across 6 supported labels. "
            "Macro AUROC degraded on external Stanford CheXpert transfer without recalibration (domain shift)."
        ),
    },
    "lungvision_phase10a_msd121_224_direct": {
        "calibration_status": "uncalibrated_sigmoid_with_cohort_thresholds (research candidate)",
        "validation_metrics": {
            "cohort": "Pooled NIH ChestX-ray14 + Stanford CheXpert Validation (N=13,703)",
            "macro_auroc": 0.9522,
            "per_disease": {
                "Cardiomegaly": {"auroc": 0.9870, "auprc": 0.9565},
                "Edema": {"auroc": 0.9704, "auprc": 0.9334},
                "Consolidation": {"auroc": 0.9385, "auprc": 0.8094},
                "Pneumonia": {"auroc": 0.9689, "auprc": 0.7775},
                "Atelectasis": {"auroc": 0.9599, "auprc": 0.9382},
                "Pneumothorax": {"auroc": 0.8883, "auprc": 0.5592},
            },
        },
        "limitations": (
            "Multi-dataset fine-tuned on 224x224 inputs; temperature-scaling transfer from Phase 7 "
            "is reference-only and standalone external validation remains experimental."
        ),
    },
    "densenet121_nih_6disease": {
        "calibration_status": "uncalibrated_sigmoid_with_nih_youden_thresholds",
        "validation_metrics": {
            "cohort": "NIH ChestX-ray14 Held-out Split (112,120 images)",
            "macro_auroc": 0.8206,
            "macro_auprc": 0.1670,
        },
        "limitations": (
            "Frozen DenseNet121 baseline trained exclusively on NIH ChestX-ray14 NLP-mined labels; "
            "sensitive to external projection and scanner domain shift."
        ),
    },
    "original_resnet18": {
        "calibration_status": "threshold_calibrated_at_90pct_sensitivity_in_cxr",
        "validation_metrics": {
            "cohort": "IN-CXR Validation / VinDr-CXR Benchmark",
            "validation_auc": 0.9332,
            "target_sensitivity": 0.90,
            "achieved_specificity": 0.7952,
        },
        "limitations": (
            "Binary Normal vs Abnormal screener only; does not attribute abnormalities to individual diseases "
            "and is excluded from disease-specific consensus denominators."
        ),
    },
    "blur_augmented_resnet18": {
        "calibration_status": "threshold_calibrated_at_90pct_sensitivity_in_cxr",
        "validation_metrics": {
            "cohort": "IN-CXR Blur-Augmented Validation / VinDr-CXR Benchmark",
            "validation_auc": 0.9380,
            "target_sensitivity": 0.90,
            "achieved_specificity": 0.8222,
        },
        "limitations": (
            "Blur-robust binary Normal vs Abnormal screener only; does not classify individual pathologies "
            "and is excluded from disease-specific consensus denominators."
        ),
    },
}


def _create_source_preview_b64(image_bytes: bytes, max_size: int = 320) -> Optional[str]:
    """Creates a clean RGB JPEG thumbnail of the analyzed radiograph for report & CAM comparison."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            rgb = img.convert("RGB")
            rgb.thumbnail((max_size, max_size), Image.Resampling.BILINEAR)
            buf = io.BytesIO()
            rgb.save(buf, format="JPEG", quality=88)
            return f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode('utf-8')}"
    except Exception:
        return None


class ModelOrchestrator:
    """Manages multi-model execution, fault isolation, consensus aggregation, and Grad-CAM."""

    def orchestrate(
        self,
        image_bytes: bytes,
        image_source: Optional[str] = "unknown",
        operating_point: Optional[str] = None,
        generate_cam: bool = False,
        cam_target_disease: Optional[str] = None,
    ) -> XRayOrchestrationResponse:
        """
        Runs all registered multi-label and binary screening models on an input chest radiograph.
        Isolates model errors so a failure in one network does not abort the study.
        """
        request_id = str(uuid.uuid4())
        total_start = time.perf_counter()

        # 1. Image Quality Screening (Fixed call to evaluate())
        quality_rep: Optional[Dict[str, Any]] = None
        quality_can_proceed = True
        try:
            rep = quality_checker.evaluate(image_bytes)
            quality_rep = rep.to_dict() if hasattr(rep, "to_dict") else None
            quality_can_proceed = bool(getattr(rep, "can_proceed", True))
        except Exception as e:
            logger.warning(f"Quality screening check error: {e}")

        source_preview_b64 = _create_source_preview_b64(image_bytes)

        multilabel_targets = [
            (
                "lungvision_phase7_msd121_224_direct",
                "Phase 7 MultiScaleDenseNet121 (Baseline Default)",
                "MultiScaleDenseNet121",
                8071942,
            ),
            (
                "lungvision_phase10a_msd121_224_direct",
                "Phase 10A MultiScaleDenseNet121 (Fine-Tuned)",
                "MultiScaleDenseNet121",
                8071942,
            ),
            (
                "densenet121_nih_6disease",
                "DenseNet121 NIH 6-Disease Classifier",
                "DenseNet121",
                6959750,
            ),
        ]
        binary_targets = [
            (
                "original_resnet18",
                "CheXpert Baseline ResNet-18 (Normal/Abnormal)",
                "ResNet18",
                11177025,
            ),
            (
                "blur_augmented_resnet18",
                "Blur-Augmented ResNet-18 (Normal/Abnormal)",
                "ResNet18",
                11177025,
            ),
        ]

        model_results: Dict[str, OrchestratedModelResult] = {}
        succeeded_count = 0
        failed_count = 0

        if not quality_can_proceed:
            # Fail safely as INCONCLUSIVE without fabricating predictions
            for m_id, d_name, arch, params in multilabel_targets:
                model_results[m_id] = OrchestratedModelResult(
                    model_id=m_id,
                    display_name=d_name,
                    architecture=arch,
                    parameters=params,
                    status="FAILED",
                    latency_ms=0.0,
                    model_type="MULTILABEL_DISEASE_CLASSIFIER",
                    is_consensus_eligible=True,
                    supported_diseases=[],
                    error=quality_rep.get("rejection_reason") if quality_rep else "Image quality insufficient",
                )
            for m_id, d_name, arch, params in binary_targets:
                model_results[m_id] = OrchestratedModelResult(
                    model_id=m_id,
                    display_name=d_name,
                    architecture=arch,
                    parameters=params,
                    status="FAILED",
                    latency_ms=0.0,
                    model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
                    is_consensus_eligible=False,
                    supported_diseases=[],
                    error=quality_rep.get("rejection_reason") if quality_rep else "Image quality insufficient",
                )
            failed_count = len(model_results)
            consensus_matrix, summary = consensus_engine.compute_consensus(
                model_results, quality_report=quality_rep
            )
            evaluated_findings = []
            evaluated_diseases: List[str] = []
        else:
            # Ensure all models in model_loader are warmed
            try:
                model_loader.load_all_models()
            except Exception as e:
                logger.warning(f"Error ensuring models loaded in model_loader: {e}")

            # 2. Execute Multi-Label Pathology Classifiers
            # Default orchestration operating point uses balanced_clinical_screening so
            # extreme-imbalance F1 cutoffs do not drop true positive findings across models.
            requested_op = operating_point or "balanced_clinical_screening"
            for m_id, d_name, arch, params in multilabel_targets:
                t0 = time.perf_counter()
                meta_info = MODEL_VALIDATION_METADATA.get(m_id, {})
                try:
                    cfg = resolve_model_configuration(m_id)
                    if requested_op in cfg.supported_operating_points:
                        model_op = requested_op
                    elif (
                        requested_op == "operating_point_B_balanced_youden"
                        and "balanced_clinical_screening" in cfg.supported_operating_points
                    ):
                        model_op = "balanced_clinical_screening"
                    else:
                        model_op = cfg.default_operating_point

                    # Run forward pass cleanly without CAM first; CAM generated post-consensus for unified target
                    res = xray_service.predict_multilabel(
                        image_bytes,
                        model_id=m_id,
                        image_source=image_source,
                        operating_point=model_op,
                        generate_cam=False,
                        cam_target_disease=cam_target_disease,
                    )
                    lat = round((time.perf_counter() - t0) * 1000.0, 2)
                    raw_probs = res.raw_probabilities or {}
                    threshs = res.thresholds or {}

                    cal_status = meta_info.get(
                        "calibration_status",
                        "uncalibrated_sigmoid_with_validated_operating_thresholds",
                    )
                    if res.is_source_validated is False:
                        cal_status = (
                            f"{cal_status}; model-specific empirical reference cutoffs unvalidated for unknown upload source"
                        )

                    model_results[m_id] = OrchestratedModelResult(
                        model_id=m_id,
                        display_name=d_name,
                        architecture=arch,
                        parameters=params,
                        checkpoint_sha256=res.checkpoint_hash,
                        status="SUCCESS",
                        latency_ms=lat,
                        model_type="MULTILABEL_DISEASE_CLASSIFIER",
                        is_consensus_eligible=True,
                        supported_diseases=list(res.predictions.keys()),
                        operating_point_id=res.operating_point_id,
                        threshold_profile_id=res.threshold_profile_id,
                        dataset_validation_context=res.dataset_validation_context,
                        validation_status=res.validation_status,
                        is_source_validated=res.is_source_validated,
                        threshold_notice=res.threshold_notice,
                        calibration_id=res.calibration_id,
                        calibration_status=cal_status,
                        calibrated_probabilities=res.calibrated_probabilities,
                        validation_metrics=meta_info.get("validation_metrics"),
                        model_limitations=meta_info.get("limitations"),
                        predictions=res.predictions,
                        raw_probabilities=raw_probs,
                        thresholds=threshs,
                        error=None,
                        gradcam=None,
                    )
                    succeeded_count += 1
                except Exception as e:
                    lat = round((time.perf_counter() - t0) * 1000.0, 2)
                    logger.error(f"Orchestration failure on {m_id}: {e}", exc_info=True)
                    model_results[m_id] = OrchestratedModelResult(
                        model_id=m_id,
                        display_name=d_name,
                        architecture=arch,
                        parameters=params,
                        checkpoint_sha256=None,
                        status="FAILED",
                        latency_ms=lat,
                        model_type="MULTILABEL_DISEASE_CLASSIFIER",
                        is_consensus_eligible=True,
                        supported_diseases=[],
                        validation_metrics=meta_info.get("validation_metrics"),
                        model_limitations=meta_info.get("limitations"),
                        error=str(e),
                    )
                    failed_count += 1

            # 3. Execute Binary Normal/Abnormal Classifiers (ResNet-18)
            for m_id, d_name, arch, params in binary_targets:
                t0 = time.perf_counter()
                meta_info = MODEL_VALIDATION_METADATA.get(m_id, {})
                try:
                    b_res = xray_service.predict_binary(image_bytes, model_id=m_id)
                    lat = round((time.perf_counter() - t0) * 1000.0, 2)
                    model_results[m_id] = OrchestratedModelResult(
                        model_id=m_id,
                        display_name=d_name,
                        architecture=arch,
                        parameters=params,
                        checkpoint_sha256=b_res.model.checkpoint_sha256,
                        status="SUCCESS",
                        latency_ms=lat,
                        model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
                        is_consensus_eligible=False,
                        supported_diseases=[],
                        operating_point_id="in_cxr_90pct_sensitivity",
                        threshold_profile_id=f"{m_id}_in_cxr_90pct_sens",
                        dataset_validation_context="IN-CXR Binary Screening Validation Cohort",
                        validation_status="VALIDATED_IN_CXR_BINARY_OPERATING_POINT",
                        is_source_validated=True,
                        threshold_notice="Calibrated at 90% sensitivity on IN-CXR for Normal vs Abnormal screening.",
                        calibration_id="in_cxr_roc_90pct_sensitivity",
                        calibration_status=meta_info.get("calibration_status"),
                        validation_metrics=meta_info.get("validation_metrics"),
                        model_limitations=meta_info.get("limitations"),
                        binary_classification=b_res.prediction.classification,
                        binary_probability=b_res.prediction.abnormal_probability,
                        thresholds={"Abnormal": b_res.prediction.calibrated_threshold},
                        error=None,
                    )
                    succeeded_count += 1
                except Exception as e:
                    lat = round((time.perf_counter() - t0) * 1000.0, 2)
                    logger.warning(f"Binary model {m_id} failed or not present: {e}")
                    model_results[m_id] = OrchestratedModelResult(
                        model_id=m_id,
                        display_name=d_name,
                        architecture=arch,
                        parameters=params,
                        checkpoint_sha256=None,
                        status="FAILED",
                        latency_ms=lat,
                        model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
                        is_consensus_eligible=False,
                        supported_diseases=[],
                        validation_metrics=meta_info.get("validation_metrics"),
                        model_limitations=meta_info.get("limitations"),
                        error=str(e),
                    )
                    failed_count += 1

            # 4. Synthesize Cross-Model Consensus & Clinical Screening Outcome
            consensus_matrix, summary = consensus_engine.compute_consensus(
                model_results, quality_report=quality_rep
            )
            evaluated_findings = consensus_engine.build_evaluated_findings(consensus_matrix)
            evaluated_diseases = list(consensus_matrix.keys())

            # 5. Generate Model-Specific Grad-CAM per Multi-Label Architecture when requested
            if generate_cam and evaluated_diseases:
                target_disease = (
                    cam_target_disease
                    if (cam_target_disease and cam_target_disease in EXPECTED_6_DISEASES)
                    else (
                        evaluated_findings[0].disease
                        if evaluated_findings
                        else max(
                            consensus_matrix.values(),
                            key=lambda item: item.mean_probability,
                        ).disease
                    )
                )
                target_idx = EXPECTED_6_DISEASES.index(target_disease)
                try:
                    with Image.open(io.BytesIO(image_bytes)) as _img:
                        pil_cam_img = _img.convert("RGB")

                    for m_id, _, _, _ in multilabel_targets:
                        m_res = model_results.get(m_id)
                        if not m_res or m_res.status != "SUCCESS":
                            continue
                        try:
                            if m_id in (
                                "lungvision_phase7_msd121_224_direct",
                                "lungvision_phase10a_msd121_224_direct",
                            ):
                                mdl, _, _ = prediction_engine.get_or_load_model(m_id)
                                inp_tensor = phase7_preprocessor.preprocess(
                                    pil_cam_img, device=prediction_engine.device
                                )
                            else:
                                mdl = model_loader.get_model(m_id)
                                inp_tensor = preprocessor.preprocess_bytes(image_bytes).to(
                                    model_loader.device
                                )

                            cam_res = gradcam_generator.generate(
                                model=mdl,
                                input_tensor=inp_tensor,
                                target_idx=target_idx,
                                original_image=pil_cam_img,
                                model_id=m_id,
                            )
                            m_res.gradcam = {
                                "disease": cam_res["disease"],
                                "target_idx": cam_res["target_idx"],
                                "model_id": m_id,
                                "target_layer": cam_res.get("target_layer"),
                                "limitation_notice": cam_res.get("limitation_notice"),
                                "heatmap_grid": cam_res.get("heatmap_grid"),
                                "overlay_base64": cam_res["overlay_base64"],
                                "heatmap_base64": cam_res["heatmap_base64"],
                            }
                        except Exception as cam_err:
                            logger.warning(f"Grad-CAM generation skipped for {m_id}: {cam_err}")
                except Exception as cam_outer_err:
                    logger.warning(f"Grad-CAM outer preparation error: {cam_outer_err}")

        total_lat = round((time.perf_counter() - total_start) * 1000.0, 2)

        unsupported = [d for d in CANONICAL_14_DISEASES if d not in consensus_matrix]
        excluded_capabilities = [
            {
                "disease": d,
                "status": "EXCLUDED_FROM_PANEL",
                "reason": "Excluded from active screening panel. No verified multi-label classification head present in loaded production models.",
            }
            for d in unsupported
        ]

        model_summary = {
            "registered_models": len(multilabel_targets) + len(binary_targets),
            "models_executed": len(multilabel_targets) + len(binary_targets),
            "models_succeeded": succeeded_count,
            "models_failed": failed_count,
            "successful_models": succeeded_count,
            "failed_models": failed_count,
            "consensus_eligible_models_count": sum(
                1
                for r in model_results.values()
                if getattr(r, "is_consensus_eligible", False) and r.status == "SUCCESS"
            ),
            "evaluated_pathologies_count": len(evaluated_diseases),
            "excluded_pathologies_count": len(excluded_capabilities),
        }

        explanation_catalog = get_explanation_catalogue_for_diseases(evaluated_diseases)

        provenance = {
            "request_id": request_id,
            "image_source": image_source or "unknown",
            "requested_operating_point": operating_point or "balanced_clinical_screening",
            "screening_decision_source": summary.screening_decision_source,
            "screening_decision_basis": summary.screening_decision_basis,
            "explanation_catalog_version": CATALOG_VERSION,
            "consensus_policy": "capability_driven_independent_threshold_voting",
        }

        return XRayOrchestrationResponse(
            request_id=request_id,
            total_latency_ms=total_lat,
            models_executed=len(multilabel_targets) + len(binary_targets),
            models_succeeded=succeeded_count,
            models_failed=failed_count,
            screening_status=summary.screening_status,
            screening_headline=summary.screening_headline,
            screening_supporting_text=summary.screening_supporting_text,
            screening_decision_source=summary.screening_decision_source,
            screening_decision_basis=summary.screening_decision_basis,
            findings_notice=summary.findings_notice,
            binary_abnormal_without_disease_match=summary.binary_abnormal_without_disease_match,
            evaluated_findings=evaluated_findings,
            binary_screening_summary=summary.binary_screening_summary,
            model_results=model_results,
            consensus_matrix=consensus_matrix,
            evaluated_diseases=evaluated_diseases,
            excluded_capabilities=excluded_capabilities,
            model_summary=model_summary,
            explanation_catalog=explanation_catalog,
            provenance=provenance,
            source_image_preview_base64=source_preview_b64,
            summary=summary,
            image_quality=quality_rep,
        )


model_orchestrator = ModelOrchestrator()
