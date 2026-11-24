from typing import Any, Dict, Optional
from fastapi import APIRouter, File, Form, HTTPException, Query, UploadFile, status
from starlette.concurrency import run_in_threadpool
from backend.app.config import settings
from backend.app.core.disease_catalog import (
    CATALOG_VERSION,
    DISEASE_EXPLANATION_CATALOG,
    get_disease_explanation,
)
from backend.app.core.model_registry import (
    CANONICAL_MULTILABEL_MODELS,
    EXPECTED_6_DISEASES,
    resolve_model_configuration,
    resolve_operating_point
)
from backend.app.core.security import validate_image_file
from backend.app.schemas.xray import (
    XRayBinaryResponse,
    XRayComparisonResponse,
    XRayMultiLabelResponse,
    XRayOrchestrationResponse
)
from backend.app.services.xray_service import xray_service
from backend.app.services.model_orchestrator import model_orchestrator
from backend.app.services.hybrid_orchestrator import _extract_image_provenance_and_sanitized_bytes
from backend.services.clinical_ai.schemas import ClinicalAIAnalysisResult
from backend.services.hybrid_evidence.engine import hybrid_evidence_engine


router = APIRouter(prefix="/xray", tags=["2D Chest X-Ray Inference"])


@router.post(
    "/predict",
    response_model=XRayMultiLabelResponse,
    status_code=status.HTTP_200_OK,
    summary="Multi-Label 6-Disease Classification"
)
async def predict_xray_multilabel(
    file: UploadFile = File(..., description="Frontal chest X-ray image (PNG, JPEG, WebP)"),
    model_id: str = Form(
        "lungvision_phase7_msd121_224_direct",
        description="Target model: 'lungvision_phase7_msd121_224_direct' (Phase 7 MultiScale Baseline Default), 'lungvision_phase10a_msd121_224_direct' (Phase 10A MultiScale Fine-Tuned Comparison), or 'densenet121_nih_6disease' (Frozen NIH Baseline)"
    ),
    image_source: Optional[str] = Form(
        "unknown",
        description="Declared image source context: 'unknown' (unvalidated arbitrary upload), 'nih_chestxray14', or 'stanford_chexpert'"
    ),
    operating_point: Optional[str] = Form(
        None,
        description="Optional operating point profile: 'operating_point_A_f1_optimal', 'operating_point_B_balanced_youden', 'operating_point_C_high_sensitivity', 'legacy_nih_default', or 'standard_0.50'"
    ),
    generate_cam: bool = Form(False, description="Generate high-resolution Grad-CAM visual explainability heatmap"),
    cam_target_disease: Optional[str] = Form(None, description="Optional target disease for Grad-CAM"),
) -> XRayMultiLabelResponse:
    """Executes multi-label screening across 6 thoracic pathologies using explicit model routing.
    
    Pathologies evaluated:
    - Cardiomegaly
    - Edema
    - Consolidation
    - Pneumonia
    - Atelectasis
    - Pneumothorax
    
    Fails closed on unknown model identifiers (no silent fallback).
    Includes verified thresholds, source validation context, and operational decision margins.
    """
    content = await file.read()
    validate_image_file(file, content, settings.MAX_IMAGE_SIZE_BYTES)

    # Validate model configuration and operating point upfront
    config = resolve_model_configuration(model_id)
    resolve_operating_point(config, operating_point)

    return await run_in_threadpool(
        xray_service.predict_multilabel,
        content,
        model_id=config.canonical_id,
        operating_point=operating_point,
        generate_cam=generate_cam,
        cam_target_disease=cam_target_disease,
        image_source=image_source
    )


@router.post(
    "/compare",
    response_model=XRayComparisonResponse,
    status_code=status.HTTP_200_OK,
    summary="Side-by-Side Phase 7 vs Phase 10A Research Comparison"
)
async def compare_xray_models(
    file: UploadFile = File(..., description="Frontal chest X-ray image (PNG, JPEG, WebP)"),
    image_source: Optional[str] = Form(
        "unknown",
        description="Declared image source context: 'unknown' (unvalidated arbitrary upload), 'nih_chestxray14', or 'stanford_chexpert'"
    ),
    operating_point: Optional[str] = Form(
        None,
        description="Optional decision operating profile"
    )
) -> XRayComparisonResponse:
    """
    Executes comparative inference on BOTH Phase 7 baseline and Phase 10A fine-tuned models.
    
    Returns side-by-side predictions and delta probabilities (Phase 10A - Phase 7).
    CRITICAL INVARIANT: Model activations are evaluated independently and are NEVER averaged.
    """
    content = await file.read()
    validate_image_file(file, content, settings.MAX_IMAGE_SIZE_BYTES)

    return await run_in_threadpool(
        xray_service.compare_models,
        content,
        image_source=image_source,
        operating_point=operating_point
    )


@router.post(
    "/predict-binary",
    response_model=XRayBinaryResponse,
    status_code=status.HTTP_200_OK,
    summary="Binary Normal vs Abnormal Classification"
)
async def predict_xray_binary(
    file: UploadFile = File(..., description="Frontal chest X-ray image"),
    model_id: str = Form(
        "original_resnet18",
        description="Target model: 'original_resnet18' or 'blur_augmented_resnet18'"
    )
) -> XRayBinaryResponse:
    """Executes binary Normal/Abnormal classification using the frozen ResNet18 checkpoints."""
    content = await file.read()
    validate_image_file(file, content, settings.MAX_IMAGE_SIZE_BYTES)
    return await run_in_threadpool(xray_service.predict_binary, content, model_id=model_id)


@router.post(
    "/orchestrate",
    response_model=XRayOrchestrationResponse,
    status_code=status.HTTP_200_OK,
    summary="Multi-Model Orchestrated Screening & Consensus Engine"
)
async def orchestrate_xray_models(
    file: UploadFile = File(..., description="Frontal chest X-ray image (PNG, JPEG, WebP)"),
    image_source: Optional[str] = Form(
        "unknown",
        description="Declared image source context: 'unknown' (unvalidated arbitrary upload), 'nih_chestxray14', or 'stanford_chexpert'"
    ),
    operating_point: Optional[str] = Form(
        None,
        description="Optional decision operating profile"
    ),
    generate_cam: bool = Form(False, description="Generate high-resolution Grad-CAM visual explainability heatmap"),
    cam_target_disease: Optional[str] = Form(None, description="Optional target disease for Grad-CAM")
) -> XRayOrchestrationResponse:
    """
    Executes all registered thoracic screening models (Phase 7 MultiScale, Phase 10A MultiScale,
    DenseNet-121 NIH, and ResNet-18) in an isolated, failure-resilient orchestration pipeline.
    
    Synthesizes a 14-disease Consensus Agreement Matrix, identifying primary consensus findings,
    disagreements, and unanimous negatives with dual patient/doctor summaries.
    """
    content = await file.read()
    validate_image_file(file, content, settings.MAX_IMAGE_SIZE_BYTES)
    filename = file.filename or "chest_xray.png"

    resp = await run_in_threadpool(
        model_orchestrator.orchestrate,
        content,
        image_source=image_source,
        operating_point=operating_point,
        generate_cam=generate_cam,
        cam_target_disease=cam_target_disease
    )
    prov = _extract_image_provenance_and_sanitized_bytes(
        content,
        filename=filename,
        examination_id=resp.request_id,
    )
    prov.pop("_sanitized_external_bytes", None)
    prov["secondary_ai_input_provenance"] = {
        "provider_id": settings.CLINICAL_AI_PROVIDER,
        "transmitted": False,
        "is_simulated": False,
        "reason": "Secondary clinical AI provider disabled pending provider approval.",
    }
    disabled_ai = ClinicalAIAnalysisResult(
        examination_id=resp.request_id,
        assessment_id=f"disabled_{resp.request_id[:8]}",
        provider_id=settings.CLINICAL_AI_PROVIDER,
        provider_type="DISABLED",
        model_version="none",
        status="DISABLED",
        is_simulated=False,
        uncertainty="UNAVAILABLE",
        error_code="PROVIDER_DISABLED",
        error_message="Secondary clinical AI provider is disabled by policy pending approval and credentials.",
        provenance={"transmitted": False},
    )
    hybrid = hybrid_evidence_engine.evaluate(
        examination_id=resp.request_id,
        ml_response=resp,
        ai_result=disabled_ai,
    )
    resp.image_provenance = prov
    resp.hybrid_evidence = hybrid.model_dump()
    return resp


@router.post(
    "/gradcam",
    status_code=status.HTTP_200_OK,
    summary="Generate Model-Specific Grad-CAM Visual Heatmap"
)
async def generate_model_gradcam(
    file: UploadFile = File(..., description="Frontal chest X-ray image"),
    model_id: str = Form(..., description="Canonical multi-label model ID"),
    target_disease: str = Form(..., description="Supported pathology name"),
) -> Dict[str, Any]:
    """
    Computes an authentic Grad-CAM saliency map strictly from the requested model's own weights.
    Never reuses one model's heatmap for another architecture.
    """
    content = await file.read()
    validate_image_file(file, content, settings.MAX_IMAGE_SIZE_BYTES)
    config = resolve_model_configuration(model_id)
    if target_disease not in config.class_names:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Unsupported pathology '{target_disease}' for model '{config.canonical_id}'. Supported: {config.class_names}",
        )

    res = await run_in_threadpool(
        xray_service.predict_multilabel,
        content,
        model_id=config.canonical_id,
        generate_cam=True,
        cam_target_disease=target_disease,
    )
    return {
        "success": True,
        "model_id": config.canonical_id,
        "architecture": config.architecture,
        "target_disease": target_disease,
        "gradcam": res.gradcam,
    }


@router.get(
    "/explanations",
    status_code=status.HTTP_200_OK,
    summary="Centralized Medically Reviewed Disease Explanation Catalogue"
)
async def get_disease_explanations(
    disease: Optional[str] = Query(None, description="Optional specific pathology name")
) -> Dict[str, Any]:
    """Returns centralized, statically reviewed explanations decoupled from model probabilities."""
    if disease:
        return {
            "catalog_version": CATALOG_VERSION,
            "disease": disease,
            "explanation": get_disease_explanation(disease),
        }
    return {
        "catalog_version": CATALOG_VERSION,
        "supported_diseases": EXPECTED_6_DISEASES,
        "catalogue": DISEASE_EXPLANATION_CATALOG,
    }


