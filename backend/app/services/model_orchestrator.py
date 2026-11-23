"""
LungVision AI 3.0 — Model Orchestrator Service.

Discovers and executes all registered thoracic screening neural networks in the repository,
providing strict isolation between model runs so individual model exceptions never compromise
the remaining inference pipeline. Passes results to the ConsensusEngine for 14-disease synthesis.
"""

import time
from typing import Any, Dict, List, Optional
import uuid

from backend.app.core.logging import logger
from backend.app.inference.quality_checker import quality_checker
from backend.app.schemas.xray import (
    OrchestratedModelResult,
    XRayOrchestrationResponse
)
from backend.app.services.consensus_engine import consensus_engine
from backend.app.services.xray_service import xray_service
from backend.app.services.model_loader import model_loader


# Standard registry of models to run in complete multi-model orchestration
ORCHESTRATED_MODEL_IDS: List[str] = [
    "lungvision_phase7_msd121_224_direct",
    "lungvision_phase10a_msd121_224_direct",
    "densenet121_nih_6disease",
    "original_resnet18",
    "blur_augmented_resnet18"
]


class ModelOrchestrator:
    """Manages multi-model execution, fault isolation, and consensus aggregation."""

    def orchestrate(
        self,
        image_bytes: bytes,
        image_source: Optional[str] = "unknown",
        operating_point: Optional[str] = None,
        generate_cam: bool = False,
        cam_target_disease: Optional[str] = None
    ) -> XRayOrchestrationResponse:
        """
        Runs all registered multi-label and binary screening models on an input chest radiograph.
        Isolates model errors so a failure in one network does not abort the study.
        """
        request_id = str(uuid.uuid4())
        total_start = time.perf_counter()

        # 1. Image Quality Screening
        quality_rep = None
        try:
            status, rep = quality_checker.check_bytes(image_bytes)
            quality_rep = rep.to_dict() if hasattr(rep, "to_dict") else None
        except Exception as e:
            logger.warning(f"Quality screening check bypassed: {e}")

        # Ensure all models in model_loader are warmed
        try:
            model_loader.load_all_models()
        except Exception as e:
            logger.warning(f"Error ensuring models loaded in model_loader: {e}")

        model_results: Dict[str, OrchestratedModelResult] = {}
        succeeded_count = 0
        failed_count = 0

        # 2. Execute Multi-Label Pathology Classifiers
        multilabel_targets = [
            ("lungvision_phase7_msd121_224_direct", "Phase 7 MultiScaleDenseNet121 (Baseline Default)", "MultiScaleDenseNet121", 8071942),
            ("lungvision_phase10a_msd121_224_direct", "Phase 10A MultiScaleDenseNet121 (Fine-Tuned)", "MultiScaleDenseNet121", 8071942),
            ("densenet121_nih_6disease", "DenseNet121 NIH 6-Disease Classifier", "DenseNet121", 6959750),
        ]

        for m_id, d_name, arch, params in multilabel_targets:
            t0 = time.perf_counter()
            try:
                # Only request CAM on the primary baseline model to preserve responsiveness
                do_cam = generate_cam and (m_id == "lungvision_phase7_msd121_224_direct")
                res = xray_service.predict_multilabel(
                    image_bytes,
                    model_id=m_id,
                    image_source=image_source,
                    operating_point=operating_point,
                    generate_cam=do_cam,
                    cam_target_disease=cam_target_disease
                )
                lat = round((time.perf_counter() - t0) * 1000.0, 2)
                raw_probs = res.raw_probabilities or {}
                threshs = res.thresholds or {}

                model_results[m_id] = OrchestratedModelResult(
                    model_id=m_id,
                    display_name=d_name,
                    architecture=arch,
                    parameters=params,
                    checkpoint_sha256=res.checkpoint_hash,
                    status="SUCCESS",
                    latency_ms=lat,
                    predictions=res.predictions,
                    raw_probabilities=raw_probs,
                    thresholds=threshs,
                    error=None,
                    gradcam=res.gradcam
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
                    error=str(e)
                )
                failed_count += 1

        # 3. Execute Binary Normal/Abnormal Classifiers (ResNet-18)
        binary_targets = [
            ("original_resnet18", "CheXpert Baseline ResNet-18 (Normal/Abnormal)", "ResNet18", 11176512),
            ("blur_augmented_resnet18", "Blur-Augmented ResNet-18 (Normal/Abnormal)", "ResNet18", 11176512),
        ]

        for m_id, d_name, arch, params in binary_targets:
            t0 = time.perf_counter()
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
                    binary_classification=b_res.prediction.classification,
                    binary_probability=b_res.prediction.abnormal_probability,
                    thresholds={"Abnormal": b_res.prediction.calibrated_threshold},
                    error=None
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
                    error=str(e)
                )
                failed_count += 1

        # 4. Synthesize Cross-Model Consensus & Clinical Summaries
        consensus_matrix, summary = consensus_engine.compute_consensus(model_results)
        total_lat = round((time.perf_counter() - total_start) * 1000.0, 2)

        return XRayOrchestrationResponse(
            request_id=request_id,
            total_latency_ms=total_lat,
            models_executed=len(multilabel_targets) + len(binary_targets),
            models_succeeded=succeeded_count,
            models_failed=failed_count,
            model_results=model_results,
            consensus_matrix=consensus_matrix,
            summary=summary,
            image_quality=quality_rep
        )


model_orchestrator = ModelOrchestrator()
