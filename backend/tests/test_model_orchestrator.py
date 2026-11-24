"""
LungVision AI 3.1.2 — Clinical Screening, Model Orchestrator & Consensus Engine Test Suite.

Covers all 14 mandatory backend verification cases:
1. Overall abnormal screening state
2. Negative screening state
3. Inconclusive screening state (empty/all-failed/insufficient quality)
4. Positive disease finding & agreement metadata
5. No positive disease findings
6. Binary model abnormal with no disease-specific positive finding
7. Disease-specific consensus agreement & denominator accuracy
8. Unsupported disease exclusion (zero NOT_EVALUATED rows)
9. Failed model exclusion from numerator and denominator
10. Missing prediction handling (never treated as negative)
11. Disease-specific threshold application
12. Complete examination, threshold, calibration & decision provenance
13. Centralized explanation catalogue lookup (reviewed & unknown/review-required)
14. No fabricated model outputs & live model-specific Grad-CAM endpoint checks
"""

from pathlib import Path
import io
from PIL import Image
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app.config import BASE_DIR
from backend.app.core.disease_catalog import (
    CATALOG_VERSION,
    get_disease_explanation,
    get_explanation_catalogue_for_diseases,
)
from backend.app.core.model_registry import EXPECTED_6_DISEASES
from backend.app.main import app
from backend.app.schemas.xray import DiseasePrediction, OrchestratedModelResult
from backend.app.services.consensus_engine import (
    CANONICAL_14_DISEASES,
    consensus_engine,
)
from backend.app.services.model_orchestrator import model_orchestrator


SAMPLE_IMAGE_PATH = BASE_DIR / "sample data" / "00022883_008.png"


@pytest.fixture
def sample_image_bytes():
    assert SAMPLE_IMAGE_PATH.exists(), f"Sample image missing at {SAMPLE_IMAGE_PATH}"
    return SAMPLE_IMAGE_PATH.read_bytes()


def _make_multilabel_result(
    model_id: str,
    display_name: str,
    positives: set[str] | None = None,
    omitted_diseases: set[str] | None = None,
    status: str = "SUCCESS",
    prob_pos: float = 0.85,
    prob_neg: float = 0.10,
    threshold: float = 0.50,
    error: str | None = None,
) -> OrchestratedModelResult:
    positives = positives or set()
    omitted_diseases = omitted_diseases or set()
    preds = {}
    if status == "SUCCESS":
        for d in EXPECTED_6_DISEASES:
            if d in omitted_diseases:
                continue
            is_pos = d in positives
            p = prob_pos if is_pos else prob_neg
            preds[d] = DiseasePrediction(
                probability=p,
                threshold=threshold,
                experimental_flag=is_pos,
                is_above_threshold=is_pos,
                classification_status="POSITIVE" if is_pos else "NEGATIVE",
                margin=round(abs(p - threshold), 4),
            )
    return OrchestratedModelResult(
        model_id=model_id,
        display_name=display_name,
        architecture="MultiScaleDenseNet121",
        parameters=8071942,
        status=status,
        latency_ms=25.0,
        model_type="MULTILABEL_DISEASE_CLASSIFIER",
        is_consensus_eligible=True,
        supported_diseases=[] if status != "SUCCESS" else list(preds.keys()),
        threshold_profile_id="test_profile",
        validation_status="VALIDATED_NIH_COHORT",
        is_source_validated=True,
        predictions=preds,
        error=error,
    )


def _make_binary_result(
    model_id: str,
    classification: str = "Normal",
    prob: float = 0.05,
    threshold: float = 0.1765,
    status: str = "SUCCESS",
) -> OrchestratedModelResult:
    return OrchestratedModelResult(
        model_id=model_id,
        display_name=f"Binary {model_id}",
        architecture="ResNet18",
        parameters=11177025,
        status=status,
        latency_ms=10.0,
        model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
        is_consensus_eligible=False,
        supported_diseases=[],
        binary_classification=classification if status == "SUCCESS" else None,
        binary_probability=prob if status == "SUCCESS" else None,
        thresholds={"Abnormal": threshold},
        error=None if status == "SUCCESS" else "Binary model runtime error",
    )


def test_inconclusive_state_on_empty_or_failed_models():
    """Case 3 & 14: Empty or all-failed models produce INCONCLUSIVE screening state with no fabricated outputs."""
    matrix, summary = consensus_engine.compute_consensus({})
    assert len(matrix) == 0
    assert summary.screening_status == "inconclusive"
    assert summary.screening_headline == "Screening result inconclusive"
    assert summary.normal_study_probability is None

    # All models failed -> still inconclusive, never Normal
    all_failed = {
        "m1": _make_multilabel_result("m1", "Model 1", status="FAILED", error="Timeout"),
        "b1": _make_binary_result("original_resnet18", status="FAILED"),
    }
    matrix2, summary2 = consensus_engine.compute_consensus(all_failed)
    assert len(matrix2) == 0
    assert summary2.screening_status == "inconclusive"


def test_inconclusive_state_on_quality_rejection():
    """Case 3: Image failing clinical quality gate yields INCONCLUSIVE without running models."""
    blank_arr = np.full((256, 256), 128, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(blank_arr, mode="L").save(buf, format="PNG")
    res = model_orchestrator.orchestrate(buf.getvalue())

    assert res.screening_status == "inconclusive"
    assert res.screening_headline == "Screening result inconclusive"
    assert res.models_succeeded == 0
    assert len(res.evaluated_findings) == 0
    assert res.image_quality is not None
    assert res.image_quality["can_proceed"] is False


def test_negative_screening_state():
    """Case 2 & 5: All supported diseases below threshold & binary normal -> no_abnormal_pattern without positive cards."""
    results = {
        "m1": _make_multilabel_result("lungvision_phase7_msd121_224_direct", "Phase 7 MultiScale"),
        "m2": _make_multilabel_result("lungvision_phase10a_msd121_224_direct", "Phase 10A MultiScale"),
        "m3": _make_multilabel_result("densenet121_nih_6disease", "DenseNet121 NIH"),
        "b1": _make_binary_result("original_resnet18", "Normal", 0.04),
        "b2": _make_binary_result("blur_augmented_resnet18", "Normal", 0.06),
    }
    matrix, summary = consensus_engine.compute_consensus(results)
    findings = consensus_engine.build_evaluated_findings(matrix)

    assert len(matrix) == 6
    assert len(findings) == 0
    assert summary.screening_status == "no_abnormal_pattern"
    assert summary.screening_headline == "No high-confidence abnormal pattern detected"
    assert summary.findings_notice == "No high-confidence supported disease finding detected"
    assert summary.binary_abnormal_without_disease_match is False
    assert "completely normal" not in summary.patient_friendly_summary.lower()


def test_positive_disease_finding_and_agreement():
    """Case 1, 4, 7 & 8: Positive disease findings use eligible denominator and exclude binary & unsupported classes."""
    results = {
        "m1": _make_multilabel_result(
            "lungvision_phase7_msd121_224_direct", "Phase 7", positives={"Consolidation"}
        ),
        "m2": _make_multilabel_result(
            "lungvision_phase10a_msd121_224_direct", "Phase 10A", positives={"Consolidation"}
        ),
        "m3": _make_multilabel_result("densenet121_nih_6disease", "DenseNet121", positives=set()),
        "b1": _make_binary_result("original_resnet18", "Abnormal", 0.72),
    }

    matrix, summary = consensus_engine.compute_consensus(results)
    findings = consensus_engine.build_evaluated_findings(matrix)

    assert summary.screening_status == "abnormal"
    assert summary.screening_headline == "Abnormal pattern detected"
    assert len(findings) == 1

    f = findings[0]
    assert f.disease == "Consolidation"
    assert f.positive_votes == 2
    assert f.eligible_successful_models == 3
    assert f.agreement_ratio == pytest.approx(2 / 3, abs=1e-3)
    assert f.agreement_text == "2 of 3 eligible models"
    assert f.explanation_key == "consolidation"
    assert f.status_label == "AI Finding"

    # Binary model excluded from disease denominators and unsupported diseases omitted
    assert "b1" not in matrix["Consolidation"].contributing_models
    for d in CANONICAL_14_DISEASES:
        if d not in EXPECTED_6_DISEASES:
            assert d not in matrix


def test_binary_abnormal_without_disease_positive_finding():
    """Case 6: Binary abnormal signal without supported disease match triggers honest Abnormal + distinction notice."""
    results = {
        "m1": _make_multilabel_result("lungvision_phase7_msd121_224_direct", "Phase 7"),
        "m2": _make_multilabel_result("lungvision_phase10a_msd121_224_direct", "Phase 10A"),
        "b1": _make_binary_result("original_resnet18", "Abnormal", 0.5491, 0.1765),
        "b2": _make_binary_result("blur_augmented_resnet18", "Abnormal", 0.9025, 0.1879),
    }

    matrix, summary = consensus_engine.compute_consensus(results)
    findings = consensus_engine.build_evaluated_findings(matrix)

    assert len(findings) == 0
    assert summary.screening_status == "abnormal"
    assert summary.screening_headline == "Abnormal pattern detected"
    assert summary.binary_abnormal_without_disease_match is True
    assert (
        summary.findings_notice
        == "Abnormal screening signal detected, but no specific supported disease finding crossed its configured threshold."
    )
    assert summary.binary_screening_summary is not None
    assert summary.binary_screening_summary.abnormal_votes == 2


def test_failed_model_and_missing_prediction_exclusion():
    """Case 9 & 10: Failed model and missing per-disease predictions never enter denominator or act as negative votes."""
    results = {
        "m1": _make_multilabel_result("m1", "Model 1", positives={"Cardiomegaly"}),
        "m2": _make_multilabel_result("m2", "Model 2", omitted_diseases={"Cardiomegaly"}),
        "m3": _make_multilabel_result("m3", "Model 3", status="FAILED", error="Checkpoint missing"),
    }

    matrix, summary = consensus_engine.compute_consensus(results)
    findings = consensus_engine.build_evaluated_findings(matrix)

    # For Cardiomegaly, only m1 evaluated it (m2 omitted it, m3 failed) -> 1 of 1 eligible models
    assert matrix["Cardiomegaly"].eligible_models_count == 1
    assert matrix["Cardiomegaly"].positive_models_count == 1
    assert matrix["Cardiomegaly"].agreement_score == 1.0
    assert "m2" not in matrix["Cardiomegaly"].contributing_models
    assert "m3" not in matrix["Cardiomegaly"].contributing_models

    # For Edema, m1 & m2 evaluated it (0 of 2) while m3 failed -> eligible_models_count == 2
    assert matrix["Edema"].eligible_models_count == 2
    assert matrix["Edema"].positive_models_count == 0
    assert findings[0].agreement_text == "1 of 1 eligible models"

    # If all multi-label predictions are missing and no binary abnormal vote -> inconclusive
    missing_all = {
        "m1": OrchestratedModelResult(
            model_id="m1",
            display_name="Empty",
            architecture="MultiScaleDenseNet121",
            parameters=8071942,
            status="SUCCESS",
            latency_ms=10.0,
            predictions={},
        )
    }
    _, sum_missing = consensus_engine.compute_consensus(missing_all)
    assert sum_missing.screening_status == "inconclusive"


def test_threshold_application_strict_inequality():
    """Case 11: Exact threshold boundary prob >= thresh determines positive voting."""
    pred_high = DiseasePrediction(probability=0.79, threshold=0.79, experimental_flag=True)
    pred_low = DiseasePrediction(probability=0.789, threshold=0.79, experimental_flag=False)
    results = {
        "m1": OrchestratedModelResult(
            model_id="m1",
            display_name="M1",
            architecture="MultiScaleDenseNet121",
            parameters=1,
            status="SUCCESS",
            latency_ms=1.0,
            predictions={"Consolidation": pred_high},
        ),
        "m2": OrchestratedModelResult(
            model_id="m2",
            display_name="M2",
            architecture="DenseNet121",
            parameters=1,
            status="SUCCESS",
            latency_ms=1.0,
            predictions={"Consolidation": pred_low},
        ),
    }
    matrix, summary = consensus_engine.compute_consensus(results)
    assert matrix["Consolidation"].positive_models_count == 1
    assert matrix["Consolidation"].eligible_models_count == 2
    assert summary.screening_status == "abnormal"


def test_disease_explanation_catalogue_lookup():
    """Case 13: Catalogue returns medically reviewed structured entries & marks unknown diseases for review."""
    cons = get_disease_explanation("Consolidation")
    assert cons["explanation_key"] == "consolidation"
    assert cons["review_status"] == "MEDICALLY_REVIEWED"
    assert "denser than usual" in cons["what_it_means"]
    assert cons["why_it_matters"]
    assert cons["ai_screening_interpretation"]
    assert cons["important_limitations"]

    cat = get_explanation_catalogue_for_diseases(EXPECTED_6_DISEASES)
    assert set(cat.keys()) == set(EXPECTED_6_DISEASES)

    unknown = get_disease_explanation("UnverifiedRareCondition")
    assert unknown["review_status"] == "REVIEW_REQUIRED"


def test_model_orchestrator_end_to_end_with_gradcam_and_provenance(sample_image_bytes):
    """Case 12 & 14: End-to-end execution produces real model outputs, provenance, catalogue, and model-specific Grad-CAMs."""
    res = model_orchestrator.orchestrate(
        sample_image_bytes,
        image_source="nih_chestxray14",
        operating_point="operating_point_A_f1_optimal",
        generate_cam=True,
    )

    assert res.models_executed == 5
    assert res.models_succeeded == 5
    assert res.screening_status in ("abnormal", "no_abnormal_pattern", "inconclusive")
    assert res.screening_headline != ""
    assert res.screening_decision_source != ""
    assert res.provenance.get("explanation_catalog_version") == CATALOG_VERSION
    assert res.image_quality is not None and res.image_quality["can_proceed"] is True
    assert res.summary.normal_study_probability is None

    # All 3 multi-label models must have their own model-specific Grad-CAM
    for m_id in (
        "lungvision_phase7_msd121_224_direct",
        "lungvision_phase10a_msd121_224_direct",
        "densenet121_nih_6disease",
    ):
        m_res = res.model_results[m_id]
        assert m_res.status == "SUCCESS"
        assert m_res.threshold_profile_id is not None
        assert m_res.calibration_status is not None
        assert m_res.gradcam is not None
        assert m_res.gradcam["model_id"] == m_id
        assert m_res.gradcam["overlay_base64"].startswith("data:image/jpeg;base64,")


def test_api_endpoints_orchestrate_explanations_and_gradcam(sample_image_bytes):
    """Verify HTTP REST endpoints /orchestrate, /explanations, and /gradcam."""
    with TestClient(app) as client:
        r = client.post(
            "/api/v1/xray/orchestrate",
            files={"file": ("test.png", sample_image_bytes, "image/png")},
            data={
                "image_source": "nih_chestxray14",
                "operating_point": "operating_point_A_f1_optimal",
                "generate_cam": "true",
            },
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["screening_status"] in ("abnormal", "no_abnormal_pattern", "inconclusive")
        assert len(data["consensus_matrix"]) == 6
        assert len(data["excluded_capabilities"]) == 8
        assert "explanation_catalog" in data
        assert "provenance" in data

        # Explanations endpoint
        r_expl = client.get("/api/v1/xray/explanations")
        assert r_expl.status_code == 200
        assert set(r_expl.json()["supported_diseases"]) == set(EXPECTED_6_DISEASES)

        # Single-model Grad-CAM endpoint
        r_cam = client.post(
            "/api/v1/xray/gradcam",
            files={"file": ("test.png", sample_image_bytes, "image/png")},
            data={
                "model_id": "densenet121_nih_6disease",
                "target_disease": "Cardiomegaly",
            },
        )
        assert r_cam.status_code == 200, r_cam.text
        cam_payload = r_cam.json()["gradcam"]
        assert cam_payload["model_id"] == "densenet121_nih_6disease"
        assert cam_payload["target_layer"] == "features.norm5"
        assert cam_payload["disease"] == "Cardiomegaly"
