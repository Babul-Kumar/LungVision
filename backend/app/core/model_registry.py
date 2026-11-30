"""
LungVision AI — Phase 9.7.2 Explicit Model Registry & Governance Configuration.

Defines immutable specifications for every supported neural architecture:
- Explicit model identifiers
- Architecture types
- Checkpoint paths & expected SHA-256 digests
- Preprocessing & normalization configurations
- Calibration identifiers & operating points
- Threshold profiles
- Verified class ordering

Fails closed on unknown model identifiers (zero silent fallback).
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from fastapi import HTTPException, status

from backend.app.config import BASE_DIR


EXPECTED_PHASE10A_SHA256 = "cbea088f0420b6a92b75a5f6583bd472b67fb723e5cf81682f3cd9a96c30bb0e"
EXPECTED_PHASE7_SHA256 = "7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23"
EXPECTED_DENSENET121_SHA256 = "8d3690cd0438587a94afb8fd2ad84c0b30f9c1cc2727ee0eb03662a02ea020af"
EXPECTED_RESNET18_ORIG_SHA256 = "a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f"
EXPECTED_RESNET18_AUG_SHA256 = "7d8634454d1ac0dfa2c2dbc8d0b08155512fb52b65c9db5a9171a5b59c7d3f24"

EXPECTED_6_DISEASES: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]


@dataclass(frozen=True)
class ModelConfiguration:
    """Immutable model architecture specification with capability classification."""
    model_id: str
    canonical_id: str
    architecture: str
    display_name: str
    task: str
    checkpoint_path: Path
    checkpoint_sha256: str
    parameter_count: int
    preprocessing_id: str
    calibration_id: str
    default_operating_point: str
    supported_operating_points: Dict[str, Dict[str, float]]
    class_names: List[str]
    input_dimensions: List[int]
    training_dataset: str
    checkpoint_epoch: int
    validation_metric_name: str
    validation_metric_value: float
    model_type: str = "MULTILABEL_DISEASE_CLASSIFIER"
    is_consensus_eligible: bool = True
    supported_diseases: List[str] = field(default_factory=lambda: list(EXPECTED_6_DISEASES))


# Phase 10A MultiScaleDenseNet121 Configuration (Primary Production Candidate)
PHASE10A_MULTISCALE_CONFIG = ModelConfiguration(
    model_id="lungvision_phase10a_msd121_224_direct",
    canonical_id="lungvision_phase10a_msd121_224_direct",
    architecture="MultiScaleDenseNet121",
    display_name="Phase 10A MultiScaleDenseNet121 (Sensitivity-Focused Fine-Tuned)",
    task="Multi-label chest X-ray disease classification (Phase 10A Validated)",
    checkpoint_path=BASE_DIR / "models" / "multiscale_densenet121" / "phase10A_best.pth",
    checkpoint_sha256=EXPECTED_PHASE10A_SHA256,
    parameter_count=8071942,
    preprocessing_id="phase10a_direct_bilinear_224",
    calibration_id="validation_ece_operating_points",
    default_operating_point="operating_point_A_f1_optimal",
    supported_operating_points={
        # Calibrated Phase 10A operating points (pooled NIH + CheXpert fine-tuning with clipped
        # pos_weight=clip(neg/pos,1,10); strictly monotonic: Point C <= Point B <= Point A).
        "operating_point_A_f1_optimal": {
            "Cardiomegaly": 0.15,
            "Edema": 0.10,
            "Consolidation": 0.16,
            "Pneumonia": 0.09,
            "Atelectasis": 0.16,
            "Pneumothorax": 0.16
        },
        "operating_point_B_balanced_youden": {
            "Cardiomegaly": 0.08,
            "Edema": 0.05,
            "Consolidation": 0.12,
            "Pneumonia": 0.06,
            "Atelectasis": 0.08,
            "Pneumothorax": 0.10
        },
        "operating_point_C_high_sensitivity": {
            "Cardiomegaly": 0.04,
            "Edema": 0.03,
            "Consolidation": 0.06,
            "Pneumonia": 0.04,
            "Atelectasis": 0.05,
            "Pneumothorax": 0.05
        },
        "balanced_clinical_screening": {
            "Cardiomegaly": 0.20,
            "Edema": 0.16,
            "Consolidation": 0.20,
            "Pneumonia": 0.16,
            "Atelectasis": 0.34,
            "Pneumothorax": 0.175
        },
        "standard_0.50": {
            "Cardiomegaly": 0.50,
            "Edema": 0.50,
            "Consolidation": 0.50,
            "Pneumonia": 0.50,
            "Atelectasis": 0.50,
            "Pneumothorax": 0.50
        }
    },
    class_names=EXPECTED_6_DISEASES,
    input_dimensions=[224, 224, 3],
    training_dataset="NIH ChestX-ray14 + Stanford CheXpert (Multi-Dataset Fine-Tuning)",
    checkpoint_epoch=8,
    validation_metric_name="Pooled Macro-AUROC",
    validation_metric_value=0.952183
)

# Phase 7 MultiScaleDenseNet121 Configuration
PHASE7_MULTISCALE_CONFIG = ModelConfiguration(
    model_id="lungvision_phase7_msd121_224_direct",
    canonical_id="lungvision_phase7_msd121_224_direct",
    architecture="MultiScaleDenseNet121",
    display_name="Phase 7 MultiScaleDenseNet121 (Multi-Scale Feature Pyramid)",
    task="Multi-label chest X-ray disease classification (Phase 7 Validated)",
    checkpoint_path=BASE_DIR / "models" / "multiscale_densenet121" / "msd121_224_weighted_bce_direct.pth",
    checkpoint_sha256=EXPECTED_PHASE7_SHA256,
    parameter_count=8071942,
    preprocessing_id="phase7_direct_bilinear_224",
    calibration_id="validation_ece_operating_points",
    default_operating_point="operating_point_A_f1_optimal",
    supported_operating_points={
        "operating_point_A_f1_optimal": {
            "Cardiomegaly": 0.87,
            "Edema": 0.94,
            "Consolidation": 0.79,
            "Pneumonia": 0.55,
            "Atelectasis": 0.67,
            "Pneumothorax": 0.77
        },
        "operating_point_B_balanced_youden": {
            "Cardiomegaly": 0.3750,
            "Edema": 0.0790,
            "Consolidation": 0.3162,
            "Pneumonia": 0.1126,
            "Atelectasis": 0.4114,
            "Pneumothorax": 0.2410
        },
        "operating_point_C_high_sensitivity": {
            "Cardiomegaly": 0.35,
            "Edema": 0.30,
            "Consolidation": 0.40,
            "Pneumonia": 0.30,
            "Atelectasis": 0.45,
            "Pneumothorax": 0.40
        },
        "balanced_clinical_screening": {
            "Cardiomegaly": 0.50,
            "Edema": 0.57,
            "Consolidation": 0.78,
            "Pneumonia": 0.55,
            "Atelectasis": 0.67,
            "Pneumothorax": 0.29
        },
        "standard_0.50": {
            "Cardiomegaly": 0.50,
            "Edema": 0.50,
            "Consolidation": 0.50,
            "Pneumonia": 0.50,
            "Atelectasis": 0.50,
            "Pneumothorax": 0.50
        }
    },
    class_names=EXPECTED_6_DISEASES,
    input_dimensions=[224, 224, 3],
    training_dataset="NIH ChestX-ray14",
    checkpoint_epoch=4,
    validation_metric_name="Macro-AUROC",
    validation_metric_value=0.819726
)

# DenseNet121 NIH Baseline Configuration
DENSENET121_NIH_CONFIG = ModelConfiguration(
    model_id="densenet121_nih_6disease",
    canonical_id="densenet121_nih_6disease",
    architecture="DenseNet121",
    display_name="DenseNet121 NIH 6-Disease Classifier (Frozen Baseline)",
    task="Multi-label chest X-ray disease classification (Frozen NIH Baseline)",
    checkpoint_path=BASE_DIR / "models" / "densenet121" / "densenet121_nih_best.pth",
    checkpoint_sha256=EXPECTED_DENSENET121_SHA256,
    parameter_count=6959750,
    preprocessing_id="torchvision_densenet121_bilinear_224",
    calibration_id="historical_nih_validation_thresholds",
    default_operating_point="legacy_nih_default",
    supported_operating_points={
        "legacy_nih_default": {
            "Cardiomegaly": 0.9502,
            "Edema": 0.8770,
            "Consolidation": 0.7329,
            "Pneumonia": 0.7529,
            "Atelectasis": 0.7495,
            "Pneumothorax": 0.5825
        },
        "balanced_clinical_screening": {
            "Cardiomegaly": 0.45,
            "Edema": 0.22,
            "Consolidation": 0.66,
            "Pneumonia": 0.32,
            "Atelectasis": 0.68,
            "Pneumothorax": 0.48
        },
        "operating_point_C_high_sensitivity": {
            "Cardiomegaly": 0.3750,
            "Edema": 0.0790,
            "Consolidation": 0.3162,
            "Pneumonia": 0.1126,
            "Atelectasis": 0.4114,
            "Pneumothorax": 0.2410
        },
        "standard_0.50": {
            "Cardiomegaly": 0.50,
            "Edema": 0.50,
            "Consolidation": 0.50,
            "Pneumonia": 0.50,
            "Atelectasis": 0.50,
            "Pneumothorax": 0.50
        }
    },
    class_names=EXPECTED_6_DISEASES,
    input_dimensions=[224, 224, 3],
    training_dataset="NIH ChestX-ray14",
    checkpoint_epoch=4,
    validation_metric_name="Macro-AUROC",
    validation_metric_value=0.820582
)


# Canonical model dictionary
MODEL_REGISTRY: Dict[str, ModelConfiguration] = {
    # Phase 7 MultiScaleDenseNet121 (Primary Production Baseline / Default)
    "lungvision_phase7_msd121_224_direct": PHASE7_MULTISCALE_CONFIG,
    "phase7": PHASE7_MULTISCALE_CONFIG,
    "phase7_multiscale": PHASE7_MULTISCALE_CONFIG,
    "multiscale_densenet121": PHASE7_MULTISCALE_CONFIG,
    "lungvision_phase7": PHASE7_MULTISCALE_CONFIG,
    "msd121_224_weighted_bce_direct": PHASE7_MULTISCALE_CONFIG,
    "default_production": PHASE7_MULTISCALE_CONFIG,
    "baseline": PHASE7_MULTISCALE_CONFIG,
    # Phase 10A MultiScaleDenseNet121 (Fine-Tuned Optional Comparison Model)
    "lungvision_phase10a_msd121_224_direct": PHASE10A_MULTISCALE_CONFIG,
    "phase10a": PHASE10A_MULTISCALE_CONFIG,
    "phase10A": PHASE10A_MULTISCALE_CONFIG,
    "phase10a_best": PHASE10A_MULTISCALE_CONFIG,
    "phase10a_multiscale": PHASE10A_MULTISCALE_CONFIG,
    "lungvision_phase10a": PHASE10A_MULTISCALE_CONFIG,
    "comparison": PHASE10A_MULTISCALE_CONFIG,
    "fine_tuned": PHASE10A_MULTISCALE_CONFIG,
    # DenseNet121 NIH Baseline
    "densenet121_nih_6disease": DENSENET121_NIH_CONFIG,
    "densenet121_nih": DENSENET121_NIH_CONFIG,
    "densenet121_baseline": DENSENET121_NIH_CONFIG,
    "legacy_densenet121": DENSENET121_NIH_CONFIG,
}

CANONICAL_MULTILABEL_MODELS: List[str] = [
    "lungvision_phase7_msd121_224_direct",
    "lungvision_phase10a_msd121_224_direct",
    "densenet121_nih_6disease"
]

CANONICAL_BINARY_MODELS: List[str] = [
    "original_resnet18",
    "blur_augmented_resnet18"
]


def get_supported_diseases() -> List[str]:
    """
    Computes the deduplicated list of diseases supported by consensus-eligible multi-label classifiers.
    Preserves canonical evaluation ordering.
    """
    supported: List[str] = []
    for model_id in CANONICAL_MULTILABEL_MODELS:
        cfg = MODEL_REGISTRY.get(model_id)
        if cfg and cfg.is_consensus_eligible:
            for d in cfg.class_names:
                if d in EXPECTED_6_DISEASES and d not in supported:
                    supported.append(d)
    return supported if supported else list(EXPECTED_6_DISEASES)


def get_consensus_eligible_models() -> List[str]:
    """Returns list of models eligible for multi-model disease consensus."""
    return [
        m_id for m_id in CANONICAL_MULTILABEL_MODELS
        if m_id in MODEL_REGISTRY and MODEL_REGISTRY[m_id].is_consensus_eligible
    ]


def resolve_model_configuration(model_id: str) -> ModelConfiguration:
    """
    Resolves requested model_id to its validated ModelConfiguration.
    Fails closed with HTTP 400 Bad Request on unknown identifiers (NO SILENT FALLBACK).
    """
    if not model_id or not isinstance(model_id, str):
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Missing or invalid model_id '{model_id}'. Allowed: {CANONICAL_MULTILABEL_MODELS}"
        )

    clean_id = model_id.strip()
    if clean_id not in MODEL_REGISTRY:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=(
                f"Unknown model identifier '{model_id}'. Silent fallback is prohibited under governance rules. "
                f"Supported multi-label models: {CANONICAL_MULTILABEL_MODELS}"
            )
        )

    return MODEL_REGISTRY[clean_id]


def resolve_operating_point(
    config: ModelConfiguration,
    requested_op: Optional[str] = None
) -> Tuple[str, Dict[str, float]]:
    """
    Resolves and validates operating point for a specific model configuration.
    Returns (operating_point_id, thresholds_dict).
    """
    if not requested_op:
        op_id = config.default_operating_point
        return op_id, config.supported_operating_points[op_id].copy()

    clean_op = requested_op.strip()
    if clean_op == "operating_point_standard_050" and "standard_0.50" in config.supported_operating_points:
        clean_op = "standard_0.50"
    if clean_op in config.supported_operating_points:
        return clean_op, config.supported_operating_points[clean_op].copy()

    # Check if requested_op is a known operating point across any model
    valid_ops = list(config.supported_operating_points.keys())
    raise HTTPException(
        status_code=status.HTTP_400_BAD_REQUEST,
        detail=(
            f"Invalid operating point '{requested_op}' for model '{config.canonical_id}'. "
            f"Supported operating points for this architecture: {valid_ops}"
        )
    )
