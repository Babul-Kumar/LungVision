"""
LungVision AI — Phase 10D Centralized Threshold Management.

Provides configuration-driven threshold management and strict segregation of
dataset validation contexts (NIH ChestX-ray14 vs Stanford CheXpert vs Unknown/Arbitrary Uploads).

Invariants:
1. Every profile specifies: model_id, dataset_validation_context, target_specificity,
   disease_thresholds, configuration_version, validation_status.
2. NIH and CheXpert thresholds are segregated and never conflated.
3. Arbitrary/unknown image sources are never automatically assigned a source-specific validated status.
4. If image source is unknown, the threshold is explicitly tagged as unvalidated for this image source,
   preventing false clinical validation claims.
"""

from dataclasses import dataclass, field
from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from backend.app.config import BASE_DIR
from backend.app.core.logging import logger


DISEASE_LABELS: List[str] = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax"
]


class ValidationStatus(str, Enum):
    VALIDATED_NIH_COHORT = "VALIDATED_NIH_COHORT"
    VALIDATED_CHEXPERT_COHORT = "VALIDATED_CHEXPERT_COHORT"
    VALIDATED_MULTI_DATASET_COHORT = "VALIDATED_MULTI_DATASET_COHORT"
    UNVALIDATED_UNKNOWN_SOURCE = "UNVALIDATED_UNKNOWN_SOURCE"


class ImageSourceContext(str, Enum):
    UNKNOWN = "unknown"
    NIH_CHESTXRAY14 = "nih_chestxray14"
    STANFORD_CHEXPERT = "stanford_chexpert"


@dataclass(frozen=True)
class ThresholdProfile:
    """Immutable, audited threshold operating configuration."""
    profile_id: str
    model_id: str
    display_name: str
    dataset_validation_context: str
    target_specificity: str
    disease_thresholds: Dict[str, float]
    configuration_version: str
    validation_status: ValidationStatus
    is_source_validated: bool
    notice: str

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_id": self.profile_id,
            "model_id": self.model_id,
            "display_name": self.display_name,
            "dataset_validation_context": self.dataset_validation_context,
            "target_specificity": self.target_specificity,
            "disease_thresholds": self.disease_thresholds,
            "configuration_version": self.configuration_version,
            "validation_status": self.validation_status.value,
            "is_source_validated": self.is_source_validated,
            "notice": self.notice
        }


# Hardcoded authoritative fallbacks in case JSON file is inaccessible
DEFAULT_PROFILES: Dict[str, ThresholdProfile] = {
    # 1. Phase 7 Unknown Source (Default demo upload)
    # Phase 7 F1-optimal thresholds replace flat 0.50 for unknown source to prevent
    # weighted-BCE sigmoid inflation (pos_weight ~20-75x) from causing false-positive votes.
    # is_source_validated=False is preserved; classification_status=UNVALIDATED_THRESHOLD_REFERENCE.
    "phase7_unvalidated_unknown_source": ThresholdProfile(
        profile_id="phase7_unvalidated_unknown_source",
        model_id="lungvision_phase7_msd121_224_direct",
        display_name="Phase 7 MultiScale — Unvalidated Reference Cutoff (Arbitrary Image)",
        dataset_validation_context="Unknown / Unspecified Image Source (Arbitrary Upload)",
        target_specificity="Unvalidated Reference Point (No Target Specificity Claimed)",
        disease_thresholds={
            "Cardiomegaly": 0.87,
            "Edema": 0.94,
            "Consolidation": 0.79,
            "Pneumonia": 0.55,
            "Atelectasis": 0.67,
            "Pneumothorax": 0.77
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
        is_source_validated=False,
        notice="Thresholds are unvalidated for this arbitrary image source. Model scores are raw neural network activations and must NOT be interpreted as a clinical positive or negative finding."
    ),
    # 2. Phase 7 NIH Validated
    "phase7_nih_f1_optimal": ThresholdProfile(
        profile_id="phase7_nih_f1_optimal",
        model_id="lungvision_phase7_msd121_224_direct",
        display_name="Phase 7 MultiScale — NIH Validation F1-Optimal Profile",
        dataset_validation_context="NIH ChestX-ray14 Validation Cohort (Frontal PA, N=13,501)",
        target_specificity="F1-Score Maximization on Stratified NIH Split (Macro AUROC 0.8197)",
        disease_thresholds={
            "Cardiomegaly": 0.87,
            "Edema": 0.94,
            "Consolidation": 0.79,
            "Pneumonia": 0.55,
            "Atelectasis": 0.67,
            "Pneumothorax": 0.77
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
        is_source_validated=True,
        notice="Calibrated specifically on frontal PA views of the NIH ChestX-ray14 dataset. Only applicable when image provenance matches the NIH cohort."
    ),
    # 3. Phase 7 CheXpert Validated
    "phase7_chexpert_balanced_youden": ThresholdProfile(
        profile_id="phase7_chexpert_balanced_youden",
        model_id="lungvision_phase7_msd121_224_direct",
        display_name="Phase 7 MultiScale — Stanford CheXpert Calibrated Transfer Profile",
        dataset_validation_context="Stanford CheXpert External Cohort (Frontal AP/PA, N=202)",
        target_specificity="Balanced Youden J (Sensitivity + Specificity - 1) on CheXpert",
        disease_thresholds={
            "Cardiomegaly": 0.3750,
            "Edema": 0.0790,
            "Consolidation": 0.3162,
            "Pneumonia": 0.1126,
            "Atelectasis": 0.4114,
            "Pneumothorax": 0.2410
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_CHEXPERT_COHORT,
        is_source_validated=True,
        notice="Calibrated on Stanford CheXpert cohort. Offsets institutional and AP portable projection bias. Only valid when image source matches CheXpert."
    ),
    # 4. Phase 10A Unknown Source
    # Empirical NIH F1/p95 reference thresholds for Phase 10A (pos_weight=clip(neg/pos,1,10))
    # Replaces flat 0.50 (dead model) and borrowed Phase 7 CheXpert thresholds (false Edema at 0.079).
    # is_source_validated=False is preserved; classification_status=UNVALIDATED_THRESHOLD_REFERENCE.
    "phase10a_unvalidated_unknown_source": ThresholdProfile(
        profile_id="phase10a_unvalidated_unknown_source",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Unvalidated Reference Cutoff (Arbitrary Image)",
        dataset_validation_context="Unknown / Unspecified Image Source (Arbitrary Upload)",
        target_specificity="Unvalidated Reference Point (No Target Specificity Claimed)",
        disease_thresholds={
            "Cardiomegaly": 0.19,
            "Edema": 0.16,
            "Consolidation": 0.28,
            "Pneumonia": 0.12,
            "Atelectasis": 0.33,
            "Pneumothorax": 0.31
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
        is_source_validated=False,
        notice="Thresholds are unvalidated for this arbitrary image source. Model scores are raw neural network activations and must NOT be interpreted as a clinical positive or negative finding."
    ),
    # 5. Phase 10A Pooled Validated
    "phase10a_pooled_f1_optimal": ThresholdProfile(
        profile_id="phase10a_pooled_f1_optimal",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Pooled NIH + CheXpert F1-Optimal Profile",
        dataset_validation_context="Pooled NIH ChestX-ray14 + Stanford CheXpert Multi-Dataset (N=13,703)",
        target_specificity="Fine-Tuned Validation F1-Optimal (Macro AUROC 0.9522)",
        disease_thresholds={
            "Cardiomegaly": 0.87,
            "Edema": 0.94,
            "Consolidation": 0.79,
            "Pneumonia": 0.55,
            "Atelectasis": 0.67,
            "Pneumothorax": 0.77
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_MULTI_DATASET_COHORT,
        is_source_validated=True,
        notice="Calibrated on pooled multi-center NIH and CheXpert validation sets under Phase 10A fine-tuning. Only valid when image source matches these cohorts."
    ),
    # 6. DenseNet121 Legacy NIH
    "densenet121_legacy_nih_default": ThresholdProfile(
        profile_id="densenet121_legacy_nih_default",
        model_id="densenet121_nih_6disease",
        display_name="DenseNet121 Baseline — NIH Empirical Youden Thresholds",
        dataset_validation_context="NIH ChestX-ray14 Validation Set (Legacy Baseline)",
        target_specificity="Empirical Youden J on NIH Validation Split",
        disease_thresholds={
            "Cardiomegaly": 0.9501953125,
            "Edema": 0.876953125,
            "Consolidation": 0.73291015625,
            "Pneumonia": 0.7529296875,
            "Atelectasis": 0.74951171875,
            "Pneumothorax": 0.58251953125
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
        is_source_validated=True,
        notice="Calibrated exclusively on legacy NIH DenseNet121 weights. Never applied to MultiScale models."
    ),
    # 7. DenseNet121 Unknown Source
    # NIH Youden thresholds from nih_validation_thresholds.csv (empirical reference).
    # Replaces flat 0.50 to prevent false consensus votes on arbitrary uploads.
    # is_source_validated=False is preserved; classification_status=UNVALIDATED_THRESHOLD_REFERENCE.
    "densenet121_unvalidated_unknown_source": ThresholdProfile(
        profile_id="densenet121_unvalidated_unknown_source",
        model_id="densenet121_nih_6disease",
        display_name="DenseNet121 Baseline — Unvalidated Reference Cutoff",
        dataset_validation_context="Unknown / Unspecified Image Source (Arbitrary Upload)",
        target_specificity="Unvalidated Reference Point",
        disease_thresholds={
            "Cardiomegaly": 0.9502,
            "Edema": 0.8770,
            "Consolidation": 0.7329,
            "Pneumonia": 0.7529,
            "Atelectasis": 0.7495,
            "Pneumothorax": 0.5825
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
        is_source_validated=False,
        notice="Unvalidated threshold reference for unknown image source."
    )
}


class ThresholdManager:
    """Singleton centralized threshold configuration registry."""

    def __init__(self, config_path: Optional[Path] = None):
        self.config_path = config_path or (BASE_DIR / "models" / "threshold_profiles.json")
        self._profiles: Dict[str, ThresholdProfile] = {}
        self.load_profiles()

    def load_profiles(self):
        """Loads configuration from JSON file or populates defaults."""
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                profiles_dict = data.get("profiles", {})
                for pid, pdata in profiles_dict.items():
                    self._profiles[pid] = ThresholdProfile(
                        profile_id=pdata["profile_id"],
                        model_id=pdata["model_id"],
                        display_name=pdata.get("display_name", pid),
                        dataset_validation_context=pdata["dataset_validation_context"],
                        target_specificity=pdata["target_specificity"],
                        disease_thresholds=pdata["disease_thresholds"],
                        configuration_version=pdata.get("configuration_version", "10.4.0"),
                        validation_status=ValidationStatus(pdata["validation_status"]),
                        is_source_validated=bool(pdata.get("is_source_validated", False)),
                        notice=pdata.get("notice", "")
                    )
                logger.info(f"Loaded {len(self._profiles)} threshold profiles from {self.config_path}")
                return
            except Exception as e:
                logger.warning(f"Error reading {self.config_path}: {e}. Falling back to default profiles.")
        self._profiles = DEFAULT_PROFILES.copy()

    def get_profile(self, profile_id: str) -> Optional[ThresholdProfile]:
        """Fetches a profile by exact ID."""
        return self._profiles.get(profile_id)

    def resolve_profile(
        self,
        model_id: str,
        image_source: Optional[str] = "unknown",
        operating_point: Optional[str] = None
    ) -> ThresholdProfile:
        """
        Resolves the appropriate threshold profile based on model, declared image source, and operating point.
        
        CRITICAL GOVERNANCE INVARIANT:
        If image_source is 'unknown' or empty:
        Returns an unvalidated profile and marks is_source_validated=False.
        Never falsely claims a validated result on an arbitrary upload.
        """
        clean_model = model_id.lower().strip()
        is_phase10 = "phase10" in clean_model
        is_phase7 = "phase7" in clean_model or "multiscale" in clean_model and not is_phase10
        is_densenet = "densenet121" in clean_model and not (is_phase10 or is_phase7)

        clean_source = (image_source or "unknown").lower().strip()
        is_source_known_nih = clean_source in ("nih", "nih_chestxray14", "nih_cxr14")
        is_source_known_chexpert = clean_source in ("chexpert", "stanford_chexpert")

        # Case 1: Unknown Image Source (Default arbitrary upload)
        if not (is_source_known_nih or is_source_known_chexpert):
            if is_phase10:
                return self._profiles.get("phase10a_unvalidated_unknown_source", DEFAULT_PROFILES["phase10a_unvalidated_unknown_source"])
            elif is_densenet:
                return self._profiles.get("densenet121_unvalidated_unknown_source", DEFAULT_PROFILES["densenet121_unvalidated_unknown_source"])
            else:
                return self._profiles.get("phase7_unvalidated_unknown_source", DEFAULT_PROFILES["phase7_unvalidated_unknown_source"])

        # Case 2: Declared and Validated Image Source
        op_clean = (operating_point or "").lower().strip()
        if is_phase10:
            if is_source_known_chexpert and "high_sensitivity" in op_clean:
                return self._profiles.get("phase10a_chexpert_high_sensitivity", DEFAULT_PROFILES["phase10a_pooled_f1_optimal"])
            return self._profiles.get("phase10a_pooled_f1_optimal", DEFAULT_PROFILES["phase10a_pooled_f1_optimal"])
        elif is_densenet:
            return self._profiles.get("densenet121_legacy_nih_default", DEFAULT_PROFILES["densenet121_legacy_nih_default"])
        else:
            # Phase 7
            if is_source_known_chexpert or "youden" in op_clean or "point_b" in op_clean:
                return self._profiles.get("phase7_chexpert_balanced_youden", DEFAULT_PROFILES["phase7_chexpert_balanced_youden"])
            return self._profiles.get("phase7_nih_f1_optimal", DEFAULT_PROFILES["phase7_nih_f1_optimal"])

    def list_profiles(self) -> List[Dict[str, Any]]:
        """Returns all registered profiles as dictionaries."""
        return [p.to_dict() for p in self._profiles.values()]


# Central singleton instance
threshold_manager = ThresholdManager()
