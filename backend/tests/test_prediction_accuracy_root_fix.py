"""Regression tests verifying the root-cause fixes for chest X-ray prediction accuracy."""

from pathlib import Path
import pytest

from backend.app.core.model_registry import PHASE10A_MULTISCALE_CONFIG
from backend.app.inference.prediction_engine import prediction_engine
from backend.app.inference.threshold_manager import ValidationStatus, threshold_manager
from backend.app.schemas.xray import DiseaseConsensusItem
from backend.app.services.consensus_engine import consensus_engine
from backend.app.services.model_orchestrator import model_orchestrator

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
TEST_DIR = REPO_ROOT / "test"


def test_unknown_source_profiles_use_empirical_reference_thresholds_not_flat_050():
    """Arbitrary uploads must not collapse calibrated weighted-BCE outputs onto flat 0.50 cutoffs."""
    p7 = threshold_manager.resolve_profile("lungvision_phase7_msd121_224_direct", image_source="unknown")
    p10 = threshold_manager.resolve_profile("lungvision_phase10a_msd121_224_direct", image_source="unknown")
    dn = threshold_manager.resolve_profile("densenet121_nih_6disease", image_source="unknown")

    for prof in (p7, p10, dn):
        assert prof.is_source_validated is False
        assert prof.validation_status == ValidationStatus.UNVALIDATED_UNKNOWN_SOURCE
        assert len(set(prof.disease_thresholds.values())) > 1

    assert p7.disease_thresholds["Edema"] == pytest.approx(0.94, abs=1e-4)
    assert p7.disease_thresholds["Pneumonia"] == pytest.approx(0.55, abs=1e-4)
    assert p10.disease_thresholds == PHASE10A_MULTISCALE_CONFIG.supported_operating_points["operating_point_A_f1_optimal"]
    assert dn.disease_thresholds["Consolidation"] == pytest.approx(0.7329, abs=1e-3)


def test_consensus_tiebreaker_uses_mean_probability_over_disease_list_order():
    """Equal vote ratios must rank higher mean_probability first instead of SUPPORTED_DISEASES order."""
    edema = DiseaseConsensusItem(
        disease="Edema",
        eligible_models_count=3,
        positive_models_count=1,
        agreement_score=0.3333,
        mean_probability=0.2299,
        consensus_status="DISAGREEMENT",
        contributing_models={"m1": {"short_name": "P7", "probability": 0.562, "threshold": 0.94}},
        clinical_significance="LOW",
        narrative_summary="Split finding",
    )
    pneumonia = DiseaseConsensusItem(
        disease="Pneumonia",
        eligible_models_count=3,
        positive_models_count=1,
        agreement_score=0.3333,
        mean_probability=0.749,
        consensus_status="ADDITIONAL_FINDINGS",
        contributing_models={"m1": {"short_name": "P7", "probability": 0.749, "threshold": 0.55}},
        clinical_significance="MODERATE",
        narrative_summary="Model-positive finding",
    )
    findings = consensus_engine.build_evaluated_findings({"Edema": edema, "Pneumonia": pneumonia})
    assert [f.disease for f in findings] == ["Pneumonia", "Edema"]


def test_pneumonia_test_image_ranks_pneumonia_primary_without_edema_false_positive():
    """Live orchestration on test/pneumonia.png should rank Pneumonia first (2/3) and not flag Edema."""
    img_path = TEST_DIR / "pneumonia.png"
    assert img_path.exists()
    img_bytes = img_path.read_bytes()

    # Governance invariant on prediction_engine still holds for unknown source
    pe_res = prediction_engine.predict(img_bytes, image_source="unknown")
    assert pe_res["is_source_validated"] is False
    for finding in pe_res["findings"].values():
        assert finding["classification_status"] == "UNVALIDATED_THRESHOLD_REFERENCE"
        assert finding["is_positive"] is False

    orch = model_orchestrator.orchestrate(img_bytes, image_source="unknown")
    assert orch.screening_status == "abnormal"
    assert len(orch.evaluated_findings) >= 1
    assert orch.evaluated_findings[0].disease == "Pneumonia"
    assert orch.evaluated_findings[0].positive_votes == 2
    assert orch.evaluated_findings[0].status_label == "AI Finding"
    flagged_names = [f.disease for f in orch.evaluated_findings]
    assert "Edema" not in flagged_names
    assert orch.model_results["lungvision_phase7_msd121_224_direct"].predictions["Edema"].is_above_threshold is False
    assert orch.model_results["lungvision_phase10a_msd121_224_direct"].predictions["Pneumonia"].is_above_threshold is True


def test_lung_consolidation_test_image_unanimous_consolidation():
    """Live orchestration on test/Lung-Consolidation-x-ray-image.webp should rank Consolidation 3/3 first."""
    img_path = TEST_DIR / "Lung-Consolidation-x-ray-image.webp"
    assert img_path.exists()
    orch = model_orchestrator.orchestrate(img_path.read_bytes(), image_source="unknown")
    assert orch.screening_status == "abnormal"
    assert orch.evaluated_findings[0].disease == "Consolidation"
    assert orch.evaluated_findings[0].positive_votes == 3
