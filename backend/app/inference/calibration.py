"""
LungVision AI — Phase 7 Thresholds & Calibration Profiles.

Stores empirical validation-derived operating points for MultiScaleDenseNet121
(msd121_224_weighted_bce_direct.pth, Val Macro AUROC: 0.819726).

Source artifacts:
- phase7 result/lungvision_phase7_final_evaluation/msd121_224_weighted_bce_direct_thresholds.csv
- phase7 result/lungvision_phase7_final_evaluation/msd121_224_weighted_bce_direct_brier_scores.csv
- phase7 result/lungvision_phase7_final_evaluation/msd121_224_weighted_bce_direct_per_disease_metrics.csv
"""

from enum import Enum
from typing import Dict, List, Optional
import numpy as np


DISEASE_LABELS = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]


class OperatingPoint(str, Enum):
    BALANCED_CLINICAL = "balanced_clinical_screening"
    F1_OPTIMAL = "operating_point_A_f1_optimal"
    BALANCED_YOUDEN = "operating_point_B_balanced_youden"
    HIGH_SENSITIVITY = "operating_point_C_high_sensitivity"


# Primary Operating Point: Validation F1-Optimal (Phase 7 Final Evaluation)
PHASE7_F1_OPTIMAL_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.87,
    "Edema": 0.94,
    "Consolidation": 0.79,
    "Pneumonia": 0.55,
    "Atelectasis": 0.67,
    "Pneumothorax": 0.77
}

# Specificity-Aligned Balanced Clinical Screening Cutoffs (calibrated across N=25,596 NIH test split)
# Eliminates weighted-BCE extreme F1 sensitivity collapse (~25% Edema / ~53% Cardiomegaly -> ~71-81%)
# while maintaining ~71-86% per-class specificity.
PHASE7_BALANCED_CLINICAL_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.50,
    "Edema": 0.57,
    "Consolidation": 0.78,
    "Pneumonia": 0.55,
    "Atelectasis": 0.67,
    "Pneumothorax": 0.29
}

# Operating Point B: Empirical Youden J-Optimal Operating Point
# J = Sensitivity + Specificity - 1 (evaluated on 13,501 patient-stratified validation radiographs)
PHASE7_BALANCED_YOUDEN_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.3750,
    "Edema": 0.0790,
    "Consolidation": 0.3162,
    "Pneumonia": 0.1126,
    "Atelectasis": 0.4114,
    "Pneumothorax": 0.2410
}

# Backward compatibility alias
PHASE7_BALANCED_THRESHOLDS = PHASE7_BALANCED_YOUDEN_THRESHOLDS

# Operating Point C: High-Sensitivity Screening Point
PHASE7_HIGH_SENSITIVITY_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.35,
    "Edema": 0.30,
    "Consolidation": 0.40,
    "Pneumonia": 0.30,
    "Atelectasis": 0.45,
    "Pneumothorax": 0.40
}

# DenseNet121 NIH Specificity-Aligned Balanced Clinical Screening Cutoffs (N=13,501 NIH val)
DENSENET121_BALANCED_CLINICAL_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.45,
    "Edema": 0.22,
    "Consolidation": 0.66,
    "Pneumonia": 0.32,
    "Atelectasis": 0.68,
    "Pneumothorax": 0.48
}

# Phase 10A MultiScaleDenseNet121 Calibrated Operating Points
# Trained with clipped pos_weight=clip(neg/pos, 1, 10) across pooled NIH + CheXpert,
# producing lower calibrated baseline priors than Phase 7's unclipped pos_weight.
# Guarantees monotonic threshold progression: Point C <= Point B <= Point A.
PHASE10A_F1_OPTIMAL_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.15,
    "Edema": 0.10,
    "Consolidation": 0.16,
    "Pneumonia": 0.09,
    "Atelectasis": 0.16,
    "Pneumothorax": 0.16
}

PHASE10A_BALANCED_CLINICAL_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.20,
    "Edema": 0.16,
    "Consolidation": 0.20,
    "Pneumonia": 0.16,
    "Atelectasis": 0.34,
    "Pneumothorax": 0.175
}

PHASE10A_BALANCED_YOUDEN_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.08,
    "Edema": 0.05,
    "Consolidation": 0.12,
    "Pneumonia": 0.06,
    "Atelectasis": 0.08,
    "Pneumothorax": 0.10
}

PHASE10A_HIGH_SENSITIVITY_THRESHOLDS: Dict[str, float] = {
    "Cardiomegaly": 0.04,
    "Edema": 0.03,
    "Consolidation": 0.06,
    "Pneumonia": 0.04,
    "Atelectasis": 0.05,
    "Pneumothorax": 0.05
}

# Empirically verified Brier calibration scores on 13,501 validation radiographs
PHASE7_BRIER_SCORES: Dict[str, float] = {
    "Cardiomegaly": 0.078781,
    "Edema": 0.103290,
    "Consolidation": 0.225532,
    "Pneumonia": 0.106051,
    "Atelectasis": 0.188885,
    "Pneumothorax": 0.117270
}

# Empirically validated per-class temperature scaling parameters (Phase 9.6 external transfer audit)
# Optimized via NLL minimization on NIH validation cohort (13,501 images), benchmarked on Stanford CheXpert (N=202)
# Preserves 100% discriminative ranking (Delta AUROC = 0.0000) while resolving overconfidence
PHASE7_PER_CLASS_TEMPERATURES: Dict[str, float] = {
    "Cardiomegaly": 1.521901,
    "Edema": 1.301662,
    "Consolidation": 1.342916,
    "Pneumonia": 0.830720,
    "Atelectasis": 1.469927,
    "Pneumothorax": 1.002794,
}


# Post-hoc Platt logistic recalibration parameters (slope a, intercept b)
# transforms raw logit z -> sigmoid(a * z + b).
# Empirically fitted via LogisticRegression on held-out NIH cohorts to remove weighted-BCE
# positive-weight intercept shift (Phase 7 N=25,596 Macro ECE: 0.261 -> 0.0035; DenseNet121 N=13,501).
PHASE7_PLATT_PARAMS: Dict[str, tuple] = {
    "Cardiomegaly": (0.516, -2.872),
    "Edema": (0.478, -3.049),
    "Consolidation": (0.463, -2.717),
    "Pneumonia": (0.337, -3.460),
    "Atelectasis": (0.687, -2.102),
    "Pneumothorax": (0.578, -1.893),
}

DENSENET121_PLATT_PARAMS: Dict[str, tuple] = {
    "Cardiomegaly": (0.477, -3.271),
    "Edema": (0.500, -3.153),
    "Consolidation": (0.570, -3.058),
    "Pneumonia": (0.411, -3.782),
    "Atelectasis": (0.681, -2.120),
    "Pneumothorax": (0.556, -2.502),
}

PHASE10A_PLATT_SLOPES: Dict[str, float] = {
    "Cardiomegaly": 0.850,
    "Edema": 0.800,
    "Consolidation": 0.700,
    "Pneumonia": 0.650,
    "Atelectasis": 0.750,
    "Pneumothorax": 0.750,
}


def apply_platt_calibration(
    logits_map: Dict[str, float],
    model_id: str = "densenet121_nih_6disease",
) -> Dict[str, float]:
    """Applies model-scoped post-hoc Platt logistic scaling sigma(a_c * z + b_c) to raw logits."""
    clean_id = (model_id or "").lower().strip()
    if "phase7" in clean_id or ("multiscale" in clean_id and "phase10" not in clean_id):
        params = PHASE7_PLATT_PARAMS
    elif "densenet121" in clean_id and "phase10" not in clean_id:
        params = DENSENET121_PLATT_PARAMS
    else:
        return {disease: float(1.0 / (1.0 + np.exp(-logit))) for disease, logit in logits_map.items()}

    calibrated = {}
    for disease, logit in logits_map.items():
        a_val, b_val = params.get(disease, (1.0, 0.0))
        z = np.clip(a_val * float(logit) + b_val, -40.0, 40.0)
        calibrated[disease] = float(1.0 / (1.0 + np.exp(-z)))
    return calibrated


def get_platt_slope(model_id: str, disease: str) -> float:
    """Returns calibrated sharpness slope for cross-model normalized log-likelihood comparison."""
    clean_id = (model_id or "").lower().strip()
    if "phase10" in clean_id:
        return PHASE10A_PLATT_SLOPES.get(disease, 0.75)
    if "phase7" in clean_id or "multiscale" in clean_id:
        return PHASE7_PLATT_PARAMS.get(disease, (0.50, 0.0))[0]
    if "densenet121" in clean_id:
        return DENSENET121_PLATT_PARAMS.get(disease, (0.50, 0.0))[0]
    return 1.0


def compute_calibrated_evidence_margin(
    probability: float,
    threshold: float,
    model_id: str,
    disease: str,
) -> float:
    """
    Computes scale-aligned calibrated log-likelihood margin above threshold:
        slope * (logit(p) - logit(tau))
    Eliminates weighted-BCE baseline probability distortion when comparing or ranking
    findings across heterogeneous models and pathologies.
    """
    eps = 1e-4
    p_c = float(np.clip(probability, eps, 1.0 - eps))
    t_c = float(np.clip(threshold, eps, 1.0 - eps))
    slope = get_platt_slope(model_id, disease)
    logit_p = float(np.log(p_c / (1.0 - p_c)))
    logit_t = float(np.log(t_c / (1.0 - t_c)))
    return float(slope * (logit_p - logit_t))


def apply_temperature_scaling(
    logits_map: Dict[str, float],
    model_id: str = "lungvision_phase7_msd121_224_direct",
) -> Dict[str, float]:
    """Applies model-scoped per-class temperature scaling to raw logits.

    Transforms raw uncalibrated logit z -> sigma(z / T_c).
    Phase 9.6 temperature parameters are validated exclusively on Phase 7
    (msd121_224_weighted_bce_direct); other architectures pass through T=1.0
    uncorrupted unless model-specific temperatures are validated.
    """
    clean_id = (model_id or "lungvision_phase7_msd121_224_direct").lower().strip()
    use_phase7_temps = ("phase7" in clean_id) or (
        "multiscale" in clean_id and "phase10" not in clean_id
    )

    calibrated = {}
    for disease, logit in logits_map.items():
        t_val = PHASE7_PER_CLASS_TEMPERATURES.get(disease, 1.0) if use_phase7_temps else 1.0
        p = 1.0 / (1.0 + np.exp(-logit / t_val))
        calibrated[disease] = float(p)
    return calibrated

# Per-disease validation metrics (AUROC / AUPRC at 0.50 baseline)
PHASE7_VALIDATION_METRICS: Dict[str, Dict[str, float]] = {
    "Cardiomegaly": {"auroc": 0.8857, "auprc": 0.2320, "sensitivity": 0.6778, "specificity": 0.8965},
    "Edema": {"auroc": 0.8758, "auprc": 0.1446, "sensitivity": 0.7368, "specificity": 0.8554},
    "Consolidation": {"auroc": 0.7945, "auprc": 0.1091, "sensitivity": 0.8153, "specificity": 0.6289},
    "Pneumonia": {"auroc": 0.7591, "auprc": 0.0300, "sensitivity": 0.5252, "specificity": 0.8496},
    "Atelectasis": {"auroc": 0.7936, "auprc": 0.3047, "sensitivity": 0.7539, "specificity": 0.6845},
    "Pneumothorax": {"auroc": 0.8095, "auprc": 0.1529, "sensitivity": 0.5846, "specificity": 0.8452}
}

# Empirical Youden operating point metrics on validation split
PHASE7_YOUDEN_VALIDATION_METRICS: Dict[str, Dict[str, float]] = {
    "Cardiomegaly": {"threshold": 0.3750, "youden_j": 0.6296, "sensitivity": 0.7741, "specificity": 0.8555},
    "Edema": {"threshold": 0.0790, "youden_j": 0.6213, "sensitivity": 0.8612, "specificity": 0.7600},
    "Consolidation": {"threshold": 0.3162, "youden_j": 0.4614, "sensitivity": 0.8018, "specificity": 0.6596},
    "Pneumonia": {"threshold": 0.1126, "youden_j": 0.4022, "sensitivity": 0.7626, "specificity": 0.6396},
    "Atelectasis": {"threshold": 0.4114, "youden_j": 0.4663, "sensitivity": 0.8015, "specificity": 0.6649},
    "Pneumothorax": {"threshold": 0.2410, "youden_j": 0.5061, "sensitivity": 0.7088, "specificity": 0.7973}
}


def compute_operating_point_metrics(
    y_true: np.ndarray,
    y_probs: np.ndarray,
    threshold: float
) -> Dict[str, float]:
    """Computes sensitivity, specificity, precision, F1, and Youden J at given threshold."""
    y_true = (np.asarray(y_true) > 0.5).astype(int)
    y_pred = (np.asarray(y_probs) >= threshold).astype(int)

    tp = int(np.sum((y_pred == 1) & (y_true == 1)))
    fp = int(np.sum((y_pred == 1) & (y_true == 0)))
    tn = int(np.sum((y_pred == 0) & (y_true == 0)))
    fn = int(np.sum((y_pred == 0) & (y_true == 1)))

    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    f1 = 2 * precision * sensitivity / (precision + sensitivity) if (precision + sensitivity) > 0 else 0.0
    youden_j = sensitivity + specificity - 1.0

    return {
        "threshold": float(threshold),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "sensitivity": float(sensitivity),
        "specificity": float(specificity),
        "precision": float(precision),
        "f1": float(f1),
        "youden_j": float(youden_j)
    }


class CalibrationManager:
    """Provides validated threshold sets and calibration metadata for Phase 7."""

    def __init__(self, default_point: OperatingPoint = OperatingPoint.F1_OPTIMAL):
        self.active_point = default_point
        self._operating_points = {
            OperatingPoint.BALANCED_CLINICAL: PHASE7_BALANCED_CLINICAL_THRESHOLDS,
            OperatingPoint.F1_OPTIMAL: PHASE7_F1_OPTIMAL_THRESHOLDS,
            OperatingPoint.BALANCED_YOUDEN: PHASE7_BALANCED_YOUDEN_THRESHOLDS,
            OperatingPoint.HIGH_SENSITIVITY: PHASE7_HIGH_SENSITIVITY_THRESHOLDS
        }

    def get_thresholds(self, point: Optional[OperatingPoint] = None) -> Dict[str, float]:
        """
        Returns the dictionary of disease-specific thresholds for the requested operating point.
        Raises ValueError if the operating point is unknown.
        """
        key = point or self.active_point
        if key not in self._operating_points:
            raise ValueError(
                f"Unknown operating point: '{key}'. Valid operating points: {list(self._operating_points.keys())}"
            )
        return self._operating_points[key].copy()

    def get_threshold(self, disease: str, point: Optional[OperatingPoint] = None) -> float:
        """
        Returns the threshold for a single disease.
        Raises ValueError if the disease or operating point is unknown.
        """
        thresholds = self.get_thresholds(point)
        if disease not in thresholds:
            raise ValueError(f"Unknown disease label: '{disease}'. Valid labels: {DISEASE_LABELS}")
        return thresholds[disease]

    def set_active_operating_point(self, point: OperatingPoint):
        """Sets the default operating point for predictions."""
        if point not in self._operating_points:
            raise ValueError(f"Unknown operating point: {point}. Valid operating points: {list(self._operating_points.keys())}")
        self.active_point = point

    def get_brier_scores(self) -> Dict[str, float]:
        return PHASE7_BRIER_SCORES.copy()

    def get_validation_metrics(self) -> Dict[str, Dict[str, float]]:
        return PHASE7_VALIDATION_METRICS.copy()

    def get_youden_metrics(self) -> Dict[str, Dict[str, float]]:
        return PHASE7_YOUDEN_VALIDATION_METRICS.copy()


calibration_manager = CalibrationManager()
