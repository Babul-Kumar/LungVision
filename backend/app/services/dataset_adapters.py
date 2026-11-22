"""
LungVision AI — Phase 9.6 External Dataset Adapter Framework.

Provides modular, standardized interfaces for multi-institutional chest X-ray cohorts:
- NIH ChestX-ray14
- Stanford CheXpert
- BIDMC MIMIC-CXR (PhysioNet Credentialed)
- BIMCV PadChest (Spain)

Features:
1. Unified metadata normalization (Patient ID, View Position, Study ID).
2. Explicit, ontologically grounded label mapping to the 6 core pathologies.
3. Configurable uncertainty resolution policies:
   - U-Ignore: Excludes uncertain (-1) cases for pure academic benchmarking.
   - U-Zero: Conservative screening policy (-1 -> 0).
   - U-Ones: Aggressive triage policy (-1 -> 1).
4. Automated duplicate detection and patient-leakage verification.
5. Formal Data Use Agreement (DUA) and credentialed access compliance reporting.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

LUNGVISION_6_PATHOLOGIES = [
    "Cardiomegaly",
    "Edema",
    "Consolidation",
    "Pneumonia",
    "Atelectasis",
    "Pneumothorax",
]


class UncertaintyPolicy(str, Enum):
    U_IGNORE = "U-Ignore"
    U_ZERO = "U-Zero"
    U_ONES = "U-Ones"


class DatasetAccessStatus(str, Enum):
    AVAILABLE = "AVAILABLE"
    BLOCKED_CREDENTIALED_DUA = "BLOCKED (Credentialed DUA Required)"
    BLOCKED_INSTITUTIONAL_AGREEMENT = "BLOCKED (Institutional Agreement Required)"
    NOT_CONFIGURED = "NOT CONFIGURED"


@dataclass
class DatasetProvenance:
    dataset_name: str
    institution: str
    access_status: DatasetAccessStatus
    access_prerequisites: List[str]
    total_images_in_source: int
    total_patients_in_source: int
    modality: str
    label_provenance: str
    citation: str


class BaseDatasetAdapter(ABC):
    """Abstract base class for chest radiograph dataset adapters."""

    def __init__(self, uncertainty_policy: UncertaintyPolicy = UncertaintyPolicy.U_IGNORE):
        self.uncertainty_policy = uncertainty_policy

    @abstractmethod
    def get_provenance(self) -> DatasetProvenance:
        pass

    @abstractmethod
    def get_label_mapping(self) -> Dict[str, Union[str, List[str]]]:
        pass

    @abstractmethod
    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        pass

    @abstractmethod
    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        pass

    def detect_duplicates_and_leakage(
        self,
        df: pd.DataFrame,
        patient_col: str = "patient_id",
        image_col: str = "image_id"
    ) -> Dict[str, Any]:
        """Detects duplicate images and evaluates patient distribution."""
        total_rows = len(df)
        unique_images = int(df[image_col].nunique()) if image_col in df.columns else total_rows
        unique_patients = int(df[patient_col].nunique()) if patient_col in df.columns else total_rows

        img_dups = total_rows - unique_images
        pat_multi_study = 0
        if patient_col in df.columns:
            counts = df[patient_col].value_counts()
            pat_multi_study = int(np.sum(counts > 1))

        return {
            "total_rows": total_rows,
            "unique_images": unique_images,
            "duplicate_image_ids": img_dups,
            "unique_patients": unique_patients,
            "patients_with_multiple_views": pat_multi_study,
            "patient_leakage_risk": img_dups > 0,
        }


class CheXpertAdapter(BaseDatasetAdapter):
    """Adapter for Stanford CheXpert dataset."""

    def get_provenance(self) -> DatasetProvenance:
        return DatasetProvenance(
            dataset_name="CheXpert",
            institution="Stanford University School of Medicine",
            access_status=DatasetAccessStatus.AVAILABLE,
            access_prerequisites=["CheXpert Research Data Use Agreement"],
            total_images_in_source=224316,
            total_patients_in_source=65240,
            modality="Frontal (AP/PA) & Lateral Radiographs",
            label_provenance="Validation set: 3-board-certified-radiologist consensus; Train set: automated NLP rule-based tagger.",
            citation="Irvin et al., CheXpert: A Large Chest Radiograph Dataset with Uncertainty Labels and Expert Comparison. AAAI 2019."
        )

    def get_label_mapping(self) -> Dict[str, str]:
        return {p: p for p in LUNGVISION_6_PATHOLOGIES}

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        required = ["Path", "Sex", "Age", "Frontal/Lateral", "AP/PA"] + LUNGVISION_6_PATHOLOGIES
        missing = [c for c in required if c not in df.columns]
        return len(missing) == 0, missing

    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        # View position
        df["view_position"] = df["AP/PA"].str.upper().str.strip()
        # Patient ID extraction if not present
        if "patient_id" not in df.columns and "Path" in df.columns:
            df["patient_id"] = df["Path"].str.extract(r"(patient\d+)", expand=False).fillna("unknown")
        # Image ID
        if "image_id" not in df.columns and "Path" in df.columns:
            df["image_id"] = df["Path"].apply(lambda p: Path(p).name)

        # Apply uncertainty policy
        for p in LUNGVISION_6_PATHOLOGIES:
            if p in df.columns:
                if self.uncertainty_policy == UncertaintyPolicy.U_IGNORE:
                    # Drop rows where pathology is -1 or mark as NaN
                    df.loc[df[p] == -1.0, p] = np.nan
                elif self.uncertainty_policy == UncertaintyPolicy.U_ZERO:
                    df.loc[df[p] == -1.0, p] = 0.0
                elif self.uncertainty_policy == UncertaintyPolicy.U_ONES:
                    df.loc[df[p] == -1.0, p] = 1.0

        return df


class NIHAdapter(BaseDatasetAdapter):
    """Adapter for NIH ChestX-ray14 dataset."""

    def get_provenance(self) -> DatasetProvenance:
        return DatasetProvenance(
            dataset_name="NIH ChestX-ray14",
            institution="National Institutes of Health Clinical Center",
            access_status=DatasetAccessStatus.AVAILABLE,
            access_prerequisites=["Publicly available NIH CC open research access"],
            total_images_in_source=112120,
            total_patients_in_source=30805,
            modality="Frontal (AP/PA) PNG images",
            label_provenance="NLP mining from radiology reports with reported 90%+ text accuracy.",
            citation="Wang et al., ChestX-ray8: Hospital-scale Chest X-ray Database and Benchmarks on Weakly-Supervised Classification. CVPR 2017."
        )

    def get_label_mapping(self) -> Dict[str, str]:
        return {p: p for p in LUNGVISION_6_PATHOLOGIES}

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        required = ["Image Index", "Patient ID", "View Position"]
        missing = [c for c in required if c not in df.columns]
        return len(missing) == 0, missing

    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["patient_id"] = df["Patient ID"].astype(str)
        df["view_position"] = df["View Position"].str.upper().str.strip()
        df["image_id"] = df["Image Index"].astype(str)
        return df


class MimicCxrAdapter(BaseDatasetAdapter):
    """Adapter for MIMIC-CXR dataset (PhysioNet credentialed)."""

    def get_provenance(self) -> DatasetProvenance:
        return DatasetProvenance(
            dataset_name="MIMIC-CXR (v2.0.0)",
            institution="Beth Israel Deaconess Medical Center / MIT LCP",
            access_status=DatasetAccessStatus.BLOCKED_CREDENTIALED_DUA,
            access_prerequisites=[
                "PhysioNet credentialed user status",
                "CITI 'Data or Specimens Only Research' certification",
                "Signed PhysioNet Credentialed Data Use Agreement (DUA)",
                "HIPAA Compliance training",
            ],
            total_images_in_source=377110,
            total_patients_in_source=65379,
            modality="DICOM (12/16-bit) & JPG formats",
            label_provenance="CheXpert and NegBio labelers executed on MIMIC-CXR free-text reports.",
            citation="Johnson et al., MIMIC-CXR, a de-identified publicly available database of chest radiographs with free-text reports. Scientific Data 2019."
        )

    def get_label_mapping(self) -> Dict[str, str]:
        return {
            "Cardiomegaly": "Cardiomegaly",
            "Edema": "Edema",
            "Consolidation": "Consolidation",
            "Pneumonia": "Pneumonia",
            "Atelectasis": "Atelectasis",
            "Pneumothorax": "Pneumothorax",
        }

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        required = ["subject_id", "study_id", "dicom_id", "ViewPosition"]
        missing = [c for c in required if c not in df.columns]
        return len(missing) == 0, missing

    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["patient_id"] = df["subject_id"].astype(str)
        df["study_id"] = df["study_id"].astype(str)
        df["image_id"] = df["dicom_id"].astype(str)
        df["view_position"] = df["ViewPosition"].str.upper().str.strip()

        # Handle uncertainties
        for p in LUNGVISION_6_PATHOLOGIES:
            if p in df.columns:
                if self.uncertainty_policy == UncertaintyPolicy.U_IGNORE:
                    df.loc[df[p] == -1.0, p] = np.nan
                elif self.uncertainty_policy == UncertaintyPolicy.U_ZERO:
                    df.loc[df[p] == -1.0, p] = 0.0
                elif self.uncertainty_policy == UncertaintyPolicy.U_ONES:
                    df.loc[df[p] == -1.0, p] = 1.0

        return df


class PadChestAdapter(BaseDatasetAdapter):
    """Adapter for BIMCV PadChest dataset (Hospital San Juan, Spain)."""

    def get_provenance(self) -> DatasetProvenance:
        return DatasetProvenance(
            dataset_name="BIMCV-PadChest",
            institution="Hospital Universitario San Juan de Alicante, Spain",
            access_status=DatasetAccessStatus.BLOCKED_INSTITUTIONAL_AGREEMENT,
            access_prerequisites=[
                "BIMCV PadChest Research Use Agreement",
                "Institutional verification via University of Alicante / CRIB",
            ],
            total_images_in_source=160868,
            total_patients_in_source=67000,
            modality="DICOM (12/14/16-bit) and 16-bit PNG",
            label_provenance="Controlled vocabulary of 117 radiological findings mapped to UMLS CUIs (27% manually annotated by radiologists, 73% mined via neural NLP).",
            citation="Bustos et al., PadChest: A large chest x-ray image dataset with multi-label annotated reports. Medical Image Analysis 2020."
        )

    def get_label_mapping(self) -> Dict[str, List[str]]:
        return {
            "Cardiomegaly": ["cardiomegaly", "heart enlargement"],
            "Edema": ["pulmonary edema", "alveolar pattern", "interstitial pattern"],
            "Consolidation": ["consolidation", "air bronchogram"],
            "Pneumonia": ["pneumonia", "infectious pneumonia", "atypical pneumonia"],
            "Atelectasis": ["atelectasis", "lobar atelectasis", "segmental atelectasis", "laminar atelectasis"],
            "Pneumothorax": ["pneumothorax", "hydropneumothorax", "tension pneumothorax"],
        }

    def validate_schema(self, df: pd.DataFrame) -> Tuple[bool, List[str]]:
        required = ["ImageID", "PatientID", "Projection", "Labels"]
        missing = [c for c in required if c not in df.columns]
        return len(missing) == 0, missing

    def normalize_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        df["patient_id"] = df["PatientID"].astype(str)
        df["image_id"] = df["ImageID"].astype(str)
        df["view_position"] = df["Projection"].str.upper().str.strip()

        # Map Spanish/UMLS labels into binary flags for the 6 pathologies
        mappings = self.get_label_mapping()
        for p, term_list in mappings.items():
            if "Labels" in df.columns:
                pattern = "|".join(term_list)
                df[p] = df["Labels"].astype(str).str.contains(pattern, case=False, regex=True).astype(float)
            else:
                df[p] = np.nan

        return df


def get_adapter(name: str, uncertainty_policy: UncertaintyPolicy = UncertaintyPolicy.U_IGNORE) -> BaseDatasetAdapter:
    """Factory function for dataset adapters."""
    name_l = name.lower().replace("-", "").replace("_", "")
    if "chexpert" in name_l:
        return CheXpertAdapter(uncertainty_policy=uncertainty_policy)
    elif "nih" in name_l or "chestxray14" in name_l:
        return NIHAdapter(uncertainty_policy=uncertainty_policy)
    elif "mimic" in name_l:
        return MimicCxrAdapter(uncertainty_policy=uncertainty_policy)
    elif "padchest" in name_l:
        return PadChestAdapter(uncertainty_policy=uncertainty_policy)
    else:
        raise ValueError(f"Unknown dataset adapter name: {name}")


# Alias for backwards compatibility
NihChestXray14Adapter = NIHAdapter

