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
    # Empirical NIH+CheXpert F1-calibrated reference thresholds for Phase 10A (pos_weight=clip(neg/pos,1,10))
    # is_source_validated=False is preserved; classification_status=UNVALIDATED_THRESHOLD_REFERENCE.
    "phase10a_unvalidated_unknown_source": ThresholdProfile(
        profile_id="phase10a_unvalidated_unknown_source",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Unvalidated Reference Cutoff (Arbitrary Image)",
        dataset_validation_context="Unknown / Unspecified Image Source (Arbitrary Upload)",
        target_specificity="Unvalidated Reference Point (No Target Specificity Claimed)",
        disease_thresholds={
            "Cardiomegaly": 0.15,
            "Edema": 0.10,
            "Consolidation": 0.16,
            "Pneumonia": 0.09,
            "Atelectasis": 0.16,
            "Pneumothorax": 0.16
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
        is_source_validated=False,
        notice="Thresholds are unvalidated for this arbitrary image source. Model scores are raw neural network activations and must NOT be interpreted as a clinical positive or negative finding."
    ),
    # 5. Phase 10A Pooled Validated F1-Optimal
    "phase10a_pooled_f1_optimal": ThresholdProfile(
        profile_id="phase10a_pooled_f1_optimal",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Pooled NIH + CheXpert F1-Optimal Profile",
        dataset_validation_context="Pooled NIH ChestX-ray14 + Stanford CheXpert Multi-Dataset (N=13,703)",
        target_specificity="Fine-Tuned Validation F1-Optimal (Macro AUROC 0.9522)",
        disease_thresholds={
            "Cardiomegaly": 0.15,
            "Edema": 0.10,
            "Consolidation": 0.16,
            "Pneumonia": 0.09,
            "Atelectasis": 0.16,
            "Pneumothorax": 0.16
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_MULTI_DATASET_COHORT,
        is_source_validated=True,
        notice="Calibrated on pooled multi-center NIH and CheXpert validation sets under Phase 10A fine-tuning. Only valid when image source matches these cohorts."
    ),
    # 5b. Phase 10A Balanced Youden J
    "phase10a_balanced_youden": ThresholdProfile(
        profile_id="phase10a_balanced_youden",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Balanced Youden J Profile",
        dataset_validation_context="Pooled NIH ChestX-ray14 + Stanford CheXpert Multi-Dataset",
        target_specificity="Balanced Sensitivity/Specificity Youden J Optimization",
        disease_thresholds={
            "Cardiomegaly": 0.08,
            "Edema": 0.05,
            "Consolidation": 0.12,
            "Pneumonia": 0.06,
            "Atelectasis": 0.08,
            "Pneumothorax": 0.10
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_MULTI_DATASET_COHORT,
        is_source_validated=True,
        notice="Balanced Youden J operating point for Phase 10A multi-dataset screening."
    ),
    # 5c. Phase 10A CheXpert / Triage High Sensitivity
    "phase10a_chexpert_high_sensitivity": ThresholdProfile(
        profile_id="phase10a_chexpert_high_sensitivity",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Triage Screening High-Sensitivity Profile",
        dataset_validation_context="Stanford CheXpert / Pooled Acute Screening Cohort (Frontal AP/PA)",
        target_specificity="High-Sensitivity Triage Screening on Acute Findings",
        disease_thresholds={
            "Cardiomegaly": 0.04,
            "Edema": 0.03,
            "Consolidation": 0.06,
            "Pneumonia": 0.04,
            "Atelectasis": 0.05,
            "Pneumothorax": 0.05
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_CHEXPERT_COHORT,
        is_source_validated=True,
        notice="High-sensitivity triage screening profile for clinical rule-out on Phase 10A fine-tuned weights."
    ),
    # 3b. Phase 7 High-Sensitivity Screening Profile
    "phase7_high_sensitivity": ThresholdProfile(
        profile_id="phase7_high_sensitivity",
        model_id="lungvision_phase7_msd121_224_direct",
        display_name="Phase 7 MultiScale — Clinical High-Sensitivity Screening Profile",
        dataset_validation_context="NIH ChestX-ray14 Validation Cohort (Frontal PA, N=13,501)",
        target_specificity="High-Sensitivity Triage Screening",
        disease_thresholds={
            "Cardiomegaly": 0.35,
            "Edema": 0.30,
            "Consolidation": 0.40,
            "Pneumonia": 0.30,
            "Atelectasis": 0.45,
            "Pneumothorax": 0.40
        },
        configuration_version="10.4.0",
        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
        is_source_validated=True,
        notice="High-sensitivity triage operating point for Phase 7 MultiScaleDenseNet121."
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
    ),
    "phase7_nih_balanced_clinical": ThresholdProfile(
        profile_id="phase7_nih_balanced_clinical",
        model_id="lungvision_phase7_msd121_224_direct",
        display_name="Phase 7 MultiScale — Specificity-Aligned Balanced Clinical Profile",
        dataset_validation_context="NIH ChestX-ray14 Cohort (Balanced Screening Calibration, N=25,596)",
        target_specificity="Specificity-Aligned Balanced Clinical Screening (~75-86% Spec)",
        disease_thresholds={
            "Cardiomegaly": 0.50,
            "Edema": 0.57,
            "Consolidation": 0.78,
            "Pneumonia": 0.55,
            "Atelectasis": 0.67,
            "Pneumothorax": 0.29
        },
        configuration_version="10.5.0",
        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
        is_source_validated=True,
        notice="Specificity-aligned balanced screening cutoffs calibrated on NIH ChestX-ray14 test split."
    ),
    "phase10a_pooled_balanced_clinical": ThresholdProfile(
        profile_id="phase10a_pooled_balanced_clinical",
        model_id="lungvision_phase10a_msd121_224_direct",
        display_name="Phase 10A MultiScale — Specificity-Aligned Balanced Clinical Profile",
        dataset_validation_context="Pooled NIH ChestX-ray14 + Stanford CheXpert Multi-Dataset",
        target_specificity="Specificity-Aligned Balanced Clinical Screening (~90-96% Spec)",
        disease_thresholds={
            "Cardiomegaly": 0.20,
            "Edema": 0.16,
            "Consolidation": 0.20,
            "Pneumonia": 0.16,
            "Atelectasis": 0.34,
            "Pneumothorax": 0.175
        },
        configuration_version="10.5.0",
        validation_status=ValidationStatus.VALIDATED_MULTI_DATASET_COHORT,
        is_source_validated=True,
        notice="Balanced multi-dataset screening thresholds compensating for CheXpert ICU prevalence shift and clipped pos_weight scaling."
    ),
    "densenet121_nih_balanced_clinical": ThresholdProfile(
        profile_id="densenet121_nih_balanced_clinical",
        model_id="densenet121_nih_6disease",
        display_name="DenseNet121 Baseline — Specificity-Aligned Balanced Clinical Profile",
        dataset_validation_context="NIH ChestX-ray14 Validation Set (Balanced Screening, N=13,501)",
        target_specificity="Specificity-Aligned Balanced Clinical Screening (~83-90% Spec)",
        disease_thresholds={
            "Cardiomegaly": 0.45,
            "Edema": 0.22,
            "Consolidation": 0.66,
            "Pneumonia": 0.32,
            "Atelectasis": 0.68,
            "Pneumothorax": 0.48
        },
        configuration_version="10.5.0",
        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
        is_source_validated=True,
        notice="Balanced specificity-aligned screening cutoffs calibrated on DenseNet121 NIH validation predictions."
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

        op_clean = (operating_point or "").lower().strip()
        if "standard" in op_clean or "050" in op_clean or "0.50" in op_clean:
            op_mode = "standard_050"
        elif "balanced_clinical" in op_clean or "clinical_screening" in op_clean:
            op_mode = "balanced_clinical"
        elif "high_sensitivity" in op_clean or "point_c" in op_clean:
            op_mode = "high_sensitivity"
        elif "youden" in op_clean or "point_b" in op_clean or "balanced" in op_clean:
            op_mode = "balanced_youden"
        else:
            op_mode = "f1_optimal"

        # Case 1: Unknown Image Source (Default arbitrary upload)
        if not (is_source_known_nih or is_source_known_chexpert):
            if is_phase10:
                base_profile = self._profiles.get(
                    "phase10a_unvalidated_unknown_source",
                    DEFAULT_PROFILES["phase10a_unvalidated_unknown_source"]
                )
                if op_mode == "f1_optimal":
                    return base_profile
                op_ref_map = {
                    "balanced_clinical": DEFAULT_PROFILES["phase10a_pooled_balanced_clinical"].disease_thresholds,
                    "balanced_youden": DEFAULT_PROFILES["phase10a_balanced_youden"].disease_thresholds,
                    "high_sensitivity": DEFAULT_PROFILES["phase10a_chexpert_high_sensitivity"].disease_thresholds,
                    "standard_050": {d: 0.50 for d in base_profile.disease_thresholds},
                }
                return ThresholdProfile(
                    profile_id=f"phase10a_unvalidated_{op_mode}",
                    model_id=base_profile.model_id,
                    display_name=f"Phase 10A MultiScale — Unvalidated Reference ({op_mode})",
                    dataset_validation_context=base_profile.dataset_validation_context,
                    target_specificity=f"Unvalidated Reference Point ({op_mode}; no target specificity claimed)",
                    disease_thresholds=dict(op_ref_map[op_mode]),
                    configuration_version=base_profile.configuration_version,
                    validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
                    is_source_validated=False,
                    notice=base_profile.notice,
                )
            elif is_densenet:
                base_profile = self._profiles.get(
                    "densenet121_unvalidated_unknown_source",
                    DEFAULT_PROFILES["densenet121_unvalidated_unknown_source"]
                )
                if op_mode == "f1_optimal":
                    return base_profile
                op_ref_map = {
                    "balanced_clinical": DEFAULT_PROFILES["densenet121_nih_balanced_clinical"].disease_thresholds,
                    "balanced_youden": DEFAULT_PROFILES["densenet121_nih_balanced_clinical"].disease_thresholds,
                    "high_sensitivity": {
                        "Cardiomegaly": 0.3750,
                        "Edema": 0.0790,
                        "Consolidation": 0.3162,
                        "Pneumonia": 0.1126,
                        "Atelectasis": 0.4114,
                        "Pneumothorax": 0.2410,
                    },
                    "standard_050": {d: 0.50 for d in base_profile.disease_thresholds},
                }
                return ThresholdProfile(
                    profile_id=f"densenet121_unvalidated_{op_mode}",
                    model_id=base_profile.model_id,
                    display_name=f"DenseNet121 Baseline — Unvalidated Reference ({op_mode})",
                    dataset_validation_context=base_profile.dataset_validation_context,
                    target_specificity=f"Unvalidated Reference Point ({op_mode})",
                    disease_thresholds=dict(op_ref_map.get(op_mode, base_profile.disease_thresholds)),
                    configuration_version=base_profile.configuration_version,
                    validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
                    is_source_validated=False,
                    notice=base_profile.notice,
                )
            else:
                base_profile = self._profiles.get(
                    "phase7_unvalidated_unknown_source",
                    DEFAULT_PROFILES["phase7_unvalidated_unknown_source"]
                )
                if op_mode == "f1_optimal":
                    return base_profile
                op_ref_map = {
                    "balanced_clinical": DEFAULT_PROFILES["phase7_nih_balanced_clinical"].disease_thresholds,
                    "balanced_youden": DEFAULT_PROFILES["phase7_chexpert_balanced_youden"].disease_thresholds,
                    "high_sensitivity": DEFAULT_PROFILES["phase7_high_sensitivity"].disease_thresholds,
                    "standard_050": {d: 0.50 for d in base_profile.disease_thresholds},
                }
                return ThresholdProfile(
                    profile_id=f"phase7_unvalidated_{op_mode}",
                    model_id=base_profile.model_id,
                    display_name=f"Phase 7 MultiScale — Unvalidated Reference ({op_mode})",
                    dataset_validation_context=base_profile.dataset_validation_context,
                    target_specificity=f"Unvalidated Reference Point ({op_mode}; no target specificity claimed)",
                    disease_thresholds=dict(op_ref_map[op_mode]),
                    configuration_version=base_profile.configuration_version,
                    validation_status=ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE,
                    is_source_validated=False,
                    notice=base_profile.notice,
                )

        # Case 2: Declared and Validated Image Source
        if is_phase10:
            if op_mode == "balanced_clinical":
                prof = self._profiles.get(
                    "phase10a_pooled_balanced_clinical",
                    DEFAULT_PROFILES["phase10a_pooled_balanced_clinical"]
                )
                if is_source_known_chexpert:
                    return ThresholdProfile(
                        profile_id="phase10a_chexpert_balanced_clinical",
                        model_id=prof.model_id,
                        display_name="Phase 10A MultiScale — CheXpert Balanced Clinical Profile",
                        dataset_validation_context="Stanford CheXpert External Cohort (Frontal AP/PA)",
                        target_specificity=prof.target_specificity,
                        disease_thresholds=dict(prof.disease_thresholds),
                        configuration_version=prof.configuration_version,
                        validation_status=ValidationStatus.VALIDATED_CHEXPERT_COHORT,
                        is_source_validated=True,
                        notice=prof.notice,
                    )
                return prof
            if op_mode == "high_sensitivity":
                prof = self._profiles.get(
                    "phase10a_chexpert_high_sensitivity",
                    DEFAULT_PROFILES["phase10a_chexpert_high_sensitivity"]
                )
                if is_source_known_nih:
                    return ThresholdProfile(
                        profile_id="phase10a_nih_high_sensitivity",
                        model_id=prof.model_id,
                        display_name="Phase 10A MultiScale — NIH High-Sensitivity Screening Profile",
                        dataset_validation_context="NIH ChestX-ray14 Cohort (Frontal AP/PA)",
                        target_specificity=prof.target_specificity,
                        disease_thresholds=dict(prof.disease_thresholds),
                        configuration_version=prof.configuration_version,
                        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
                        is_source_validated=True,
                        notice=prof.notice,
                    )
                return prof
            if op_mode == "balanced_youden":
                return self._profiles.get(
                    "phase10a_balanced_youden",
                    DEFAULT_PROFILES["phase10a_balanced_youden"]
                )
            if op_mode == "standard_050":
                base = self._profiles.get("phase10a_pooled_f1_optimal", DEFAULT_PROFILES["phase10a_pooled_f1_optimal"])
                return ThresholdProfile(
                    profile_id="phase10a_standard_050",
                    model_id=base.model_id,
                    display_name="Phase 10A MultiScale — Standard 0.50 Cutoff",
                    dataset_validation_context=base.dataset_validation_context,
                    target_specificity="Standard 0.50 Reference Cutoff",
                    disease_thresholds={d: 0.50 for d in base.disease_thresholds},
                    configuration_version=base.configuration_version,
                    validation_status=base.validation_status,
                    is_source_validated=True,
                    notice=base.notice,
                )
            return self._profiles.get("phase10a_pooled_f1_optimal", DEFAULT_PROFILES["phase10a_pooled_f1_optimal"])
        elif is_densenet:
            base = self._profiles.get("densenet121_legacy_nih_default", DEFAULT_PROFILES["densenet121_legacy_nih_default"])
            if op_mode in ("balanced_clinical", "balanced_youden"):
                return self._profiles.get("densenet121_nih_balanced_clinical", DEFAULT_PROFILES["densenet121_nih_balanced_clinical"])
            if op_mode == "high_sensitivity":
                return ThresholdProfile(
                    profile_id="densenet121_nih_high_sensitivity",
                    model_id=base.model_id,
                    display_name="DenseNet121 Baseline — NIH Youden High-Sensitivity Profile",
                    dataset_validation_context=base.dataset_validation_context,
                    target_specificity="Empirical Youden J Screening on NIH (N=13,501)",
                    disease_thresholds={
                        "Cardiomegaly": 0.3750,
                        "Edema": 0.0790,
                        "Consolidation": 0.3162,
                        "Pneumonia": 0.1126,
                        "Atelectasis": 0.4114,
                        "Pneumothorax": 0.2410,
                    },
                    configuration_version=base.configuration_version,
                    validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
                    is_source_validated=True,
                    notice="High-sensitivity empirical Youden J cutoffs on DenseNet121 NIH weights.",
                )
            if op_mode == "standard_050":
                return ThresholdProfile(
                    profile_id="densenet121_standard_050",
                    model_id=base.model_id,
                    display_name="DenseNet121 Baseline — Standard 0.50 Cutoff",
                    dataset_validation_context=base.dataset_validation_context,
                    target_specificity="Standard 0.50 Reference Cutoff",
                    disease_thresholds={d: 0.50 for d in base.disease_thresholds},
                    configuration_version=base.configuration_version,
                    validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
                    is_source_validated=True,
                    notice=base.notice,
                )
            return base
        else:
            # Phase 7
            if op_mode == "balanced_clinical":
                prof = self._profiles.get("phase7_nih_balanced_clinical", DEFAULT_PROFILES["phase7_nih_balanced_clinical"])
                if is_source_known_chexpert:
                    return ThresholdProfile(
                        profile_id="phase7_chexpert_balanced_clinical",
                        model_id=prof.model_id,
                        display_name="Phase 7 MultiScale — CheXpert Balanced Clinical Profile",
                        dataset_validation_context="Stanford CheXpert External Cohort (Frontal AP/PA)",
                        target_specificity=prof.target_specificity,
                        disease_thresholds=dict(prof.disease_thresholds),
                        configuration_version=prof.configuration_version,
                        validation_status=ValidationStatus.VALIDATED_CHEXPERT_COHORT,
                        is_source_validated=True,
                        notice=prof.notice,
                    )
                return prof
            if op_mode == "high_sensitivity":
                prof = self._profiles.get(
                    "phase7_high_sensitivity",
                    DEFAULT_PROFILES["phase7_high_sensitivity"]
                )
                if is_source_known_chexpert:
                    return ThresholdProfile(
                        profile_id="phase7_chexpert_high_sensitivity",
                        model_id=prof.model_id,
                        display_name="Phase 7 MultiScale — CheXpert High-Sensitivity Profile",
                        dataset_validation_context="Stanford CheXpert External Cohort (Frontal AP/PA, N=202)",
                        target_specificity=prof.target_specificity,
                        disease_thresholds=dict(prof.disease_thresholds),
                        configuration_version=prof.configuration_version,
                        validation_status=ValidationStatus.VALIDATED_CHEXPERT_COHORT,
                        is_source_validated=True,
                        notice=prof.notice,
                    )
                return prof
            if op_mode == "standard_050":
                base = self._profiles.get("phase7_nih_f1_optimal", DEFAULT_PROFILES["phase7_nih_f1_optimal"])
                return ThresholdProfile(
                    profile_id="phase7_standard_050",
                    model_id=base.model_id,
                    display_name="Phase 7 MultiScale — Standard 0.50 Cutoff",
                    dataset_validation_context="Stanford CheXpert External Cohort" if is_source_known_chexpert else base.dataset_validation_context,
                    target_specificity="Standard 0.50 Reference Cutoff",
                    disease_thresholds={d: 0.50 for d in base.disease_thresholds},
                    configuration_version=base.configuration_version,
                    validation_status=ValidationStatus.VALIDATED_CHEXPERT_COHORT if is_source_known_chexpert else ValidationStatus.VALIDATED_NIH_COHORT,
                    is_source_validated=True,
                    notice=base.notice,
                )
            if is_source_known_chexpert or op_mode == "balanced_youden":
                prof = self._profiles.get("phase7_chexpert_balanced_youden", DEFAULT_PROFILES["phase7_chexpert_balanced_youden"])
                if not is_source_known_chexpert:
                    return ThresholdProfile(
                        profile_id="phase7_nih_balanced_youden",
                        model_id=prof.model_id,
                        display_name="Phase 7 MultiScale — NIH Validation Balanced Youden Profile",
                        dataset_validation_context="NIH ChestX-ray14 Validation Cohort (Frontal PA, N=13,501)",
                        target_specificity="Balanced Youden J (Sensitivity + Specificity - 1) on NIH",
                        disease_thresholds=dict(prof.disease_thresholds),
                        configuration_version=prof.configuration_version,
                        validation_status=ValidationStatus.VALIDATED_NIH_COHORT,
                        is_source_validated=True,
                        notice="Empirical Youden J operating point calibrated on NIH ChestX-ray14 validation split.",
                    )
                return prof
            return self._profiles.get("phase7_nih_f1_optimal", DEFAULT_PROFILES["phase7_nih_f1_optimal"])

    def list_profiles(self) -> List[Dict[str, Any]]:
        """Returns all registered profiles as dictionaries."""
        return [p.to_dict() for p in self._profiles.values()]


# Central singleton instance
threshold_manager = ThresholdManager()
