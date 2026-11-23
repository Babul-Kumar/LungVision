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


def apply_temperature_scaling(logits_map: Dict[str, float]) -> Dict[str, float]:
    """Applies Phase 9.6 validated per-class temperature scaling to raw logits.
    
    Transforms raw uncalibrated logit z -> sigma(z / T_c).
    """
    calibrated = {}
    for disease, logit in logits_map.items():
        t_val = PHASE7_PER_CLASS_TEMPERATURES.get(disease, 1.0)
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
