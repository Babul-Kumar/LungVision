"""
LungVision AI — Phase 8.2 Dataset Provenance & Patient-Level Leakage Audit Tests
Test File: backend/tests/test_phase8_2_dataset_provenance.py

Verifies:
1. Strict patient-level separation across NIH ChestX-ray14 splits (0 patient overlap between train, val, and test).
2. Manifest completeness and exact row counts matching Phase 7 freeze.
3. Patient isolation in the LIDC-IDRI SSM PCA derivation cohort (train vs held-out test).
4. Integrity of dataset inventory manifest.
"""

from pathlib import Path
import pandas as pd
import pytest

from backend.app.config import BASE_DIR

NIH_SPLIT_MANIFEST_PATH = (
    BASE_DIR / "research" / "phase7_recovery" / "lungvision_phase7" / "manifests" / "nih_phase7_split_manifest.csv"
)
SSM_TRAIN_PATIENTS_PATH = BASE_DIR / "research" / "3d_reconstruction" / "ssm" / "train_patients.csv"
SSM_VAL_PATIENTS_PATH = BASE_DIR / "research" / "3d_reconstruction" / "ssm" / "validation_patients.csv"
SSM_TEST_PATIENTS_PATH = BASE_DIR / "research" / "3d_reconstruction" / "ssm" / "test_patients.csv"
DATASET_INVENTORY_PATH = BASE_DIR / "data" / "manifests" / "dataset_inventory_audit.csv"


def test_nih_manifest_presence_and_dimensions():
    """NIH split manifest must exist and contain exactly 112,120 rows covering 30,805 unique patients."""
    assert NIH_SPLIT_MANIFEST_PATH.exists(), f"NIH split manifest not found at {NIH_SPLIT_MANIFEST_PATH}"
    df = pd.read_csv(NIH_SPLIT_MANIFEST_PATH)
    assert len(df) == 112120
    assert df["Patient ID"].nunique() == 30805


def test_nih_patient_level_leakage_absence():
    """
    Critical Governance Assertion:
    There must be zero patient overlap between train, validation, and test splits.
    """
    df = pd.read_csv(NIH_SPLIT_MANIFEST_PATH)
    train_patients = set(df[df["split"] == "train"]["Patient ID"])
    val_patients = set(df[df["split"] == "validation"]["Patient ID"])
    test_patients = set(df[df["split"] == "test"]["Patient ID"])

    assert len(train_patients) == 23806
    assert len(val_patients) == 4202
    assert len(test_patients) == 2797

    # Patient-level leakage audit
    overlap_train_val = train_patients.intersection(val_patients)
    overlap_train_test = train_patients.intersection(test_patients)
    overlap_val_test = val_patients.intersection(test_patients)

    assert len(overlap_train_val) == 0, f"Patient leakage between train and val: {len(overlap_train_val)}"
    assert len(overlap_train_test) == 0, f"Patient leakage between train and test: {len(overlap_train_test)}"
    assert len(overlap_val_test) == 0, f"Patient leakage between val and test: {len(overlap_val_test)}"


def test_ssm_pca_patient_level_isolation():
    """
    Critical Geometry Governance Assertion:
    Patients in the held-out test cohort (65 patients) must not be present in the SSM PCA training cohort (301 patients).
    """
    assert SSM_TRAIN_PATIENTS_PATH.exists()
    assert SSM_TEST_PATIENTS_PATH.exists()

    df_train = pd.read_csv(SSM_TRAIN_PATIENTS_PATH)
    df_test = pd.read_csv(SSM_TEST_PATIENTS_PATH)

    train_p = set(df_train["patient_id"])
    test_p = set(df_test["patient_id"])

    assert len(train_p) == 301
    assert len(test_p) == 65

    overlap = train_p.intersection(test_p)
    assert len(overlap) == 0, f"SSM test patients leaked into PCA training set: {overlap}"


def test_dataset_inventory_completeness():
    """Dataset inventory audit artifact must exist and catalog all core cohorts."""
    assert DATASET_INVENTORY_PATH.exists()
    df_inv = pd.read_csv(DATASET_INVENTORY_PATH)
    assert len(df_inv) >= 5
    names = df_inv["dataset_name"].tolist()
    assert any("NIH ChestX-ray14" in n for n in names)
    assert any("CheXpert" in n for n in names)
    assert any("LIDC-IDRI" in n for n in names)
