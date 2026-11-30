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
    """Live orchestration on test/pneumonia.png should rank Pneumonia #1 (3/3) and not flag Edema."""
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
    flagged_names = [f.disease for f in orch.evaluated_findings]
    assert flagged_names[0] == "Pneumonia"
    pneumonia_item = orch.evaluated_findings[0]
    assert pneumonia_item.positive_votes == 3
    assert pneumonia_item.finding_tier == "multi_model_agreement"
    assert pneumonia_item.status_label == "AI Finding"
    assert "Edema" not in flagged_names
    assert orch.model_results["lungvision_phase7_msd121_224_direct"].predictions["Edema"].is_above_threshold is False
    assert orch.model_results["lungvision_phase10a_msd121_224_direct"].predictions["Pneumonia"].is_above_threshold is True
    assert orch.model_results["lungvision_phase10a_msd121_224_direct"].predictions["Consolidation"].is_above_threshold is True


def test_lung_consolidation_test_image_unanimous_consolidation():
    """Live orchestration on test/Lung-Consolidation-x-ray-image.webp should rank Consolidation 3/3 first."""
    img_path = TEST_DIR / "Lung-Consolidation-x-ray-image.webp"
    assert img_path.exists()
    orch = model_orchestrator.orchestrate(img_path.read_bytes(), image_source="unknown")
    assert orch.screening_status == "abnormal"
    assert orch.evaluated_findings[0].disease == "Consolidation"
    assert orch.evaluated_findings[0].positive_votes == 3


def test_cardiomegaly_and_edema_clinical_cases_not_dropped():
    """Cardiomegaly.jpg and Edema.jpg must rank true pathologies at top instead of being dropped by F1 cutoffs."""
    cardio = model_orchestrator.orchestrate((TEST_DIR / "Cardiomegaly.jpg").read_bytes(), image_source="unknown")
    assert cardio.screening_status == "abnormal"
    assert cardio.evaluated_findings[0].disease == "Cardiomegaly"
    assert cardio.evaluated_findings[0].positive_votes == 3

    edema = model_orchestrator.orchestrate((TEST_DIR / "Edema.jpg").read_bytes(), image_source="unknown")
    assert edema.screening_status == "abnormal"
    top_two = [f.disease for f in edema.evaluated_findings[:2]]
    assert "Cardiomegaly" in top_two and "Edema" in top_two
    edema_item = next(f for f in edema.evaluated_findings if f.disease == "Edema")
    assert edema_item.positive_votes >= 2
    assert edema_item.finding_tier == "multi_model_agreement"


def test_sample_frontal_has_zero_primary_consensus_false_positives():
    """Normal PA demo radiograph must not trigger any multi-model disease consensus or Atelectasis FP."""
    sample_frontal = REPO_ROOT / "frontend" / "public" / "samples" / "sample_frontal.png"
    if not sample_frontal.exists():
        pytest.skip("sample_frontal.png not found")
    orch = model_orchestrator.orchestrate(sample_frontal.read_bytes(), image_source="unknown")
    assert orch.summary.primary_consensus_findings == []
    flagged = {f.disease for f in orch.evaluated_findings}
    assert "Atelectasis" not in flagged


def test_densenet121_platt_calibration_distinct_from_raw():
    """DenseNet121 calibrated_probabilities must apply empirical Platt scaling instead of raw identity passthrough."""
    from backend.app.services.xray_service import xray_service
    res = xray_service.predict_multilabel(
        (TEST_DIR / "Cardiomegaly.jpg").read_bytes(),
        model_id="densenet121_nih_6disease",
        operating_point="balanced_clinical_screening",
    )
    assert res.operating_point_id == "balanced_clinical_screening"
    assert res.calibrated_probabilities["Cardiomegaly"] != res.raw_probabilities["Cardiomegaly"]
    assert 0.0 < res.calibrated_probabilities["Cardiomegaly"] < 1.0


def test_pneumothorax_test_image_no_longer_dropped():
    """Live orchestration on test/Pneumothorax.jpeg must flag Pneumothorax via calibrated Phase 10A and Balanced Youden."""
    img_path = TEST_DIR / "Pneumothorax.jpeg"
    assert img_path.exists()
    img_bytes = img_path.read_bytes()

    # Point A (default): Phase 10A calibrated cutoff detects Pneumothorax (~0.179 >= 0.16)
    orch_a = model_orchestrator.orchestrate(img_bytes, image_source="unknown")
    assert orch_a.screening_status == "abnormal"
    assert any(f.disease == "Pneumothorax" for f in orch_a.evaluated_findings)
    assert orch_a.model_results["lungvision_phase10a_msd121_224_direct"].predictions["Pneumothorax"].is_above_threshold is True

    # Point B (Balanced Youden): both Phase 10A and Phase 7 must honor Balanced Youden even for unknown source
    orch_b = model_orchestrator.orchestrate(
        img_bytes,
        image_source="unknown",
        operating_point="operating_point_B_balanced_youden",
    )
    assert orch_b.screening_status == "abnormal"
    pnx_finding = next((f for f in orch_b.evaluated_findings if f.disease == "Pneumothorax"), None)
    assert pnx_finding is not None
    assert pnx_finding.positive_votes >= 2
    assert orch_b.model_results["lungvision_phase7_msd121_224_direct"].predictions["Pneumothorax"].is_above_threshold is True


def test_operating_point_selection_and_monotonicity_across_sources():
    """operating_point must be honored on both unknown and validated cohorts with Point C <= Point B <= Point A for Phase 10A."""
    for src, expected_valid in (("unknown", False), ("nih_chestxray14", True), ("stanford_chexpert", True)):
        p10_a = threshold_manager.resolve_profile("lungvision_phase10a_msd121_224_direct", src, "operating_point_A_f1_optimal")
        p10_b = threshold_manager.resolve_profile("lungvision_phase10a_msd121_224_direct", src, "operating_point_B_balanced_youden")
        p10_c = threshold_manager.resolve_profile("lungvision_phase10a_msd121_224_direct", src, "operating_point_C_high_sensitivity")
        for prof in (p10_a, p10_b, p10_c):
            assert prof.is_source_validated is expected_valid
        for d in p10_a.disease_thresholds:
            assert p10_c.disease_thresholds[d] <= p10_b.disease_thresholds[d] <= p10_a.disease_thresholds[d]

    p7_c = threshold_manager.resolve_profile("lungvision_phase7_msd121_224_direct", "unknown", "operating_point_C_high_sensitivity")
    assert p7_c.is_source_validated is False
    assert p7_c.disease_thresholds["Cardiomegaly"] == pytest.approx(0.35, abs=1e-4)


def test_temperature_scaling_scoped_strictly_to_phase7():
    """Phase 7 temperature scaling must not distort Phase 10A or DenseNet121 logits."""
    from backend.app.inference.calibration import apply_temperature_scaling
    logits = {"Cardiomegaly": -5.0, "Edema": -6.0, "Pneumonia": -4.0}
    p7 = apply_temperature_scaling(logits, model_id="lungvision_phase7_msd121_224_direct")
    p10 = apply_temperature_scaling(logits, model_id="lungvision_phase10a_msd121_224_direct")
    assert p7["Cardiomegaly"] != p10["Cardiomegaly"]
    # T=1.0 passthrough check
    import math
    assert p10["Cardiomegaly"] == pytest.approx(1.0 / (1.0 + math.exp(5.0)), abs=1e-6)
    assert p10["Edema"] == pytest.approx(1.0 / (1.0 + math.exp(6.0)), abs=1e-6)
