"""
Comprehensive test suite for LungVision AI Hybrid Clinical AI Architecture (Phases 2–8).

Tests:
- Provider registry / factory governance (blocks Gemini/general LLMs, keeps disabled by default, isolates mock)
- Enterprise provider HTTPS client transport behavior (timeout/retries, auth 401/403, 5xx unavailable, invalid JSON)
- Finding normalizer, controlled synonyms, external unmapped isolation, binary ResNet-18 exclusion
- All 10 hybrid comparison outcomes & non-negotiable invariants
- Asynchronous hybrid orchestration, idempotency, examination isolation, RBAC auth, encryption at rest, deletion
- Research 4-arm benchmark & patient-level split leakage enforcement
"""

import asyncio
import io
import json
import sqlite3
import tempfile
from pathlib import Path
from typing import Any, Dict

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.app.config import settings
from backend.app.core.auth import issue_workstation_token, minimize_patient_identifier
from backend.app.core.model_registry import EXPECTED_6_DISEASES
from backend.app.main import app
from backend.app.schemas.xray import (
    DiseasePrediction,
    OrchestratedModelResult,
    StudyConsensusSummary,
    XRayOrchestrationResponse,
)
from backend.app.services.audit_store import HybridAuditStore
from backend.app.services.hybrid_orchestrator import HybridOrchestratorService
from backend.services.clinical_ai.exceptions import (
    ProviderAuthError,
    ProviderDisabledError,
    ProviderInvalidResponseError,
    ProviderNotConfiguredError,
    ProviderPolicyViolationError,
    ProviderTimeoutError,
    ProviderUnavailableError,
)
from backend.services.clinical_ai.provider_factory import ClinicalProviderFactory
from backend.services.clinical_ai.provider_registry import provider_registry
from backend.services.clinical_ai.providers.approved_provider import (
    ApprovedEnterpriseClinicalProvider,
)
from backend.services.clinical_ai.providers.mock_provider import (
    MockClinicalImagingProvider,
)
from backend.services.clinical_ai.schemas import (
    ClinicalAIAnalysisResult,
    ClinicalAIFindingObservation,
    ExaminationContext,
)
from backend.services.hybrid_evidence.engine import hybrid_evidence_engine
from backend.services.hybrid_evidence.validation_benchmark import (
    enforce_patient_level_separation,
    evaluate_four_arm_hybrid_study,
)


def _sample_radiograph_bytes() -> bytes:
    sample = Path("sample data/00000032_035.png")
    if sample.exists():
        return sample.read_bytes()
    img = Image.new("RGB", (256, 256), color=(110, 120, 130))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_ml_response(
    *,
    cardiomegaly_pos: bool = True,
    edema_pos: bool = False,
    ml_failed: bool = False,
    binary_abnormal: bool = False,
) -> XRayOrchestrationResponse:
    if ml_failed:
        model_results = {
            "lungvision_phase7_msd121_224_direct": OrchestratedModelResult(
                model_id="lungvision_phase7_msd121_224_direct",
                display_name="Phase 7 MSD121",
                architecture="MultiScaleDenseNet121",
                parameters=8071942,
                status="FAILED",
                latency_ms=0.0,
                error="Simulated ML failure",
            ),
            "original_resnet18": OrchestratedModelResult(
                model_id="original_resnet18",
                display_name="Original ResNet18",
                architecture="ResNet18",
                parameters=11177025,
                status="FAILED",
                latency_ms=0.0,
                model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
                is_consensus_eligible=False,
                error="Simulated ML failure",
            ),
        }
        return XRayOrchestrationResponse(
            request_id="req_ml_fail",
            total_latency_ms=10.0,
            models_executed=2,
            models_succeeded=0,
            models_failed=2,
            screening_status="inconclusive",
            screening_headline="Screening result inconclusive",
            model_results=model_results,
            consensus_matrix={},
            evaluated_diseases=[],
            summary=StudyConsensusSummary(
                screening_status="inconclusive",
                primary_consensus_findings=[],
                additional_findings=[],
                disagreements=[],
                concurrence_negatives=[],
                overall_clinical_status="INCONCLUSIVE",
                patient_friendly_summary="Inconclusive",
                doctor_technical_summary="Inconclusive",
            ),
        )

    def _preds(p_cardio: float, p_edema: float) -> Dict[str, DiseasePrediction]:
        out: Dict[str, DiseasePrediction] = {}
        for d in EXPECTED_6_DISEASES:
            if d == "Cardiomegaly":
                p, t = (p_cardio, 0.87)
            elif d == "Edema":
                p, t = (p_edema, 0.94)
            else:
                p, t = (0.12, 0.70)
            out[d] = DiseasePrediction(
                probability=p,
                threshold=t,
                experimental_flag=(p >= t),
                is_above_threshold=(p >= t),
            )
        return out

    c_prob = 0.92 if cardiomegaly_pos else 0.25
    e_prob = 0.96 if edema_pos else 0.15

    model_results = {
        "lungvision_phase7_msd121_224_direct": OrchestratedModelResult(
            model_id="lungvision_phase7_msd121_224_direct",
            display_name="Phase 7 MSD121",
            architecture="MultiScaleDenseNet121",
            parameters=8071942,
            checkpoint_sha256="7dc735ee00d9e57ece14cd33f2bdbd1e7fd226adca41cdb692ba0af2a33a9b23",
            status="SUCCESS",
            latency_ms=42.0,
            model_type="MULTILABEL_DISEASE_CLASSIFIER",
            is_consensus_eligible=True,
            supported_diseases=list(EXPECTED_6_DISEASES),
            threshold_profile_id="phase7_nih_f1_optimal",
            calibration_status="temperature_scaled_probabilities_available",
            validation_status="VALIDATED_NIH_COHORT",
            predictions=_preds(c_prob, e_prob),
        ),
        # Binary ResNet-18 even if Abnormal MUST never enter individual disease denominator
        "original_resnet18": OrchestratedModelResult(
            model_id="original_resnet18",
            display_name="Original ResNet18",
            architecture="ResNet18",
            parameters=11177025,
            checkpoint_sha256="a293bd9e441b2713e62b7de208611bf7cc97676ea1291ce2818ff3a497528b2f",
            status="SUCCESS",
            latency_ms=15.0,
            model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
            is_consensus_eligible=False,
            supported_diseases=[],
            binary_classification="Abnormal" if binary_abnormal else "Normal",
            binary_probability=0.81 if binary_abnormal else 0.05,
            thresholds={"Abnormal": 0.1764627248048782},
        ),
    }
    screening_status = (
        "abnormal" if (cardiomegaly_pos or edema_pos or binary_abnormal) else "no_abnormal_pattern"
    )
    return XRayOrchestrationResponse(
        request_id="req_ml_ok",
        total_latency_ms=65.0,
        models_executed=2,
        models_succeeded=2,
        models_failed=0,
        screening_status=screening_status,
        screening_headline=(
            "Abnormal pattern detected"
            if screening_status == "abnormal"
            else "No high-confidence abnormal pattern detected"
        ),
        model_results=model_results,
        consensus_matrix={},
        evaluated_diseases=list(EXPECTED_6_DISEASES),
        summary=StudyConsensusSummary(
            screening_status=screening_status,
            primary_consensus_findings=[],
            additional_findings=[],
            disagreements=[],
            concurrence_negatives=[],
            overall_clinical_status="ALERT" if screening_status == "abnormal" else "NORMAL",
            patient_friendly_summary="Summary",
            doctor_technical_summary="Summary",
        ),
    )


def test_provider_governance_blocks_gemini_defaults_disabled_and_isolates_mock():
    # General LLM / Gemini blocked fail-closed
    with pytest.raises(ProviderPolicyViolationError):
        provider_registry.get_metadata("gemini-2.5-flash")
    with pytest.raises(ProviderPolicyViolationError):
        ClinicalProviderFactory.create("gemini")

    # Default 'disabled' raises ProviderDisabledError (never calls network)
    with pytest.raises(ProviderDisabledError):
        ClinicalProviderFactory.create("disabled")

    # Mock strictly isolated unless allow_mock=True AND allow_simulated=True & clinical_mode=False
    with pytest.raises(ProviderPolicyViolationError):
        ClinicalProviderFactory.create("mock_sandbox_provider", allow_mock=False)

    mock_provider = MockClinicalImagingProvider()
    clinical_ctx = ExaminationContext(
        examination_id="exam_test_1",
        image_sha256="a" * 64,
        clinical_mode=True,
        allow_simulated=False,
    )
    with pytest.raises(ProviderPolicyViolationError):
        asyncio.run(mock_provider.analyze_image(b"fake", clinical_ctx))

    sandbox_ctx = ExaminationContext(
        examination_id="exam_test_2",
        image_sha256="b" * 64,
        clinical_mode=False,
        allow_simulated=True,
        scenario_hint="agreement",
    )
    sim_res = asyncio.run(mock_provider.analyze_image(b"fake", sandbox_ctx))
    assert sim_res.is_simulated is True
    assert sim_res.provider_type == "SIMULATED_MOCK"
    assert "NOT FOR CLINICAL USE" in sim_res.provenance["simulation_warning"]


def test_approved_enterprise_provider_http_transport_and_failure_modes():
    # Unconfigured provider rejects cleanly without outbound HTTP
    unconf = ApprovedEnterpriseClinicalProvider(enabled=True, clinical_approved=True)
    ctx = ExaminationContext(examination_id="ex_http", image_sha256="c" * 64)
    with pytest.raises(ProviderNotConfiguredError):
        asyncio.run(unconf.analyze_image(b"png", ctx))

    # Non-HTTPS URL rejected
    http_bad = ApprovedEnterpriseClinicalProvider(
        enabled=True,
        clinical_approved=True,
        api_url="http://external-provider.example.com/analyze",
        api_key="secret",
    )
    with pytest.raises(ProviderPolicyViolationError):
        asyncio.run(http_bad.analyze_image(b"png", ctx))

    # Success response
    def handler_ok(request: httpx.Request) -> httpx.Response:
        assert request.headers["Authorization"] == "Bearer topsecret"
        return httpx.Response(
            200,
            json={
                "assessment_id": "ext_123",
                "model_version": "qxr-v4",
                "findings": [
                    {"label": "Cardiomegaly", "status": "SUPPORTS", "uncertainty": "LOW"},
                    {"label": "Pleural Effusion", "status": "SUPPORTS", "uncertainty": "MODERATE"},
                ],
                "evaluated_findings": ["Cardiomegaly", "Edema", "Pleural Effusion"],
            },
        )

    client_ok = ApprovedEnterpriseClinicalProvider(
        enabled=True,
        clinical_approved=True,
        api_url="https://approved.example.in/v1/analyze",
        api_key="topsecret",
        transport=httpx.MockTransport(handler_ok),
    )
    ok_res = asyncio.run(client_ok.analyze_image(b"png", ctx))
    assert ok_res.status == "SUCCESS"
    assert ok_res.is_simulated is False
    assert ok_res.assessment_id == "ext_123"

    # Auth failure 401 -> ProviderAuthError
    auth_client = ApprovedEnterpriseClinicalProvider(
        enabled=True,
        clinical_approved=True,
        api_url="https://approved.example.in/v1/analyze",
        api_key="bad",
        transport=httpx.MockTransport(lambda r: httpx.Response(401, json={"detail": "unauthorized"})),
    )
    with pytest.raises(ProviderAuthError):
        asyncio.run(auth_client.analyze_image(b"png", ctx))

    # 503 Unavailable with retries exhausted -> ProviderUnavailableError
    calls = {"n": 0}

    def handler_503(r: httpx.Request) -> httpx.Response:
        calls["n"] += 1
        return httpx.Response(503, text="Service unavailable")

    retry_client = ApprovedEnterpriseClinicalProvider(
        enabled=True,
        clinical_approved=True,
        api_url="https://approved.example.in/v1/analyze",
        api_key="k",
        max_retries=1,
        transport=httpx.MockTransport(handler_503),
    )
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(retry_client.analyze_image(b"png", ctx))
    assert calls["n"] == 2

    # Timeout -> ProviderTimeoutError
    def handler_to(r: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("timed out")

    to_client = ApprovedEnterpriseClinicalProvider(
        enabled=True,
        clinical_approved=True,
        api_url="https://approved.example.in/v1/analyze",
        api_key="k",
        max_retries=0,
        transport=httpx.MockTransport(handler_to),
    )
    with pytest.raises(ProviderTimeoutError):
        asyncio.run(to_client.analyze_image(b"png", ctx))

    # Invalid malformed JSON / invalid qualitative tag -> ProviderInvalidResponseError
    bad_json_client = ApprovedEnterpriseClinicalProvider(
        enabled=True,
        clinical_approved=True,
        api_url="https://approved.example.in/v1/analyze",
        api_key="k",
        transport=httpx.MockTransport(lambda r: httpx.Response(200, json={"findings": [{"label": "Edema", "status": "95%"}]})),
    )
    with pytest.raises(ProviderInvalidResponseError):
        asyncio.run(bad_json_client.analyze_image(b"png", ctx))


def test_all_10_hybrid_comparison_states_and_invariants():
    # Scenario A: Active ML + Active AI exercising AGREEMENT, AGREEMENT_NEGATIVE,
    # DISAGREEMENT_ML_POSITIVE, DISAGREEMENT_AI_POSITIVE, ML_POSITIVE_AI_UNCERTAIN,
    # ML_NEGATIVE_AI_UNCERTAIN, SECONDARY_AI_UNAVAILABLE_FOR_FINDING, UNMAPPED_FINDING
    ml_resp = _make_ml_response(cardiomegaly_pos=True, edema_pos=True, binary_abnormal=True)
    # Remove Pneumothorax prediction on Phase 7 only? Instead evaluate partial missing AI label:
    # Edema -> DISAGREEMENT_ML_POSITIVE (DOES_NOT_SUPPORT)
    # Cardiomegaly -> AGREEMENT (SUPPORTS via synonym "cardiac enlargement")
    # Consolidation -> ML negative vs SUPPORTS -> DISAGREEMENT_AI_POSITIVE
    # Atelectasis -> ML negative vs DOES_NOT_SUPPORT -> AGREEMENT_NEGATIVE
    # Pneumonia -> ML negative vs UNCERTAIN -> ML_NEGATIVE_AI_UNCERTAIN
    # Pneumothorax -> not in ai evaluated_finding_labels -> SECONDARY_AI_UNAVAILABLE_FOR_FINDING
    # Pleural Effusion -> external unmapped -> UNMAPPED_FINDING
    ai_ok = ClinicalAIAnalysisResult(
        examination_id="ex_10states",
        assessment_id="assess_1",
        provider_id="approved_enterprise_cxr",
        provider_type="APPROVED_CLINICAL_SAMD",
        model_version="v2",
        status="SUCCESS",
        findings=[
            ClinicalAIFindingObservation(raw_label="Cardiac Enlargement", status="SUPPORTS", uncertainty="LOW"),
            ClinicalAIFindingObservation(raw_label="Edema", status="DOES_NOT_SUPPORT", uncertainty="MODERATE"),
            ClinicalAIFindingObservation(raw_label="Consolidation", status="SUPPORTS", uncertainty="LOW"),
            ClinicalAIFindingObservation(raw_label="Atelectasis", status="DOES_NOT_SUPPORT", uncertainty="LOW"),
            ClinicalAIFindingObservation(raw_label="Pneumonia", status="UNCERTAIN", uncertainty="HIGH"),
            ClinicalAIFindingObservation(raw_label="Pleural Effusion", status="SUPPORTS", uncertainty="MODERATE"),
        ],
        evaluated_finding_labels=["Cardiac Enlargement", "Edema", "Consolidation", "Atelectasis", "Pneumonia", "Pleural Effusion"],
    )

    syn = hybrid_evidence_engine.evaluate("ex_10states", ml_resp, ai_ok)
    assert syn.execution_status == "ML_COMPLETE_AI_COMPLETE"
    assert syn.clinical_status == "NOT_CONFIRMED"
    assert syn.comparisons["cardiomegaly"].comparison == "AGREEMENT"
    assert syn.comparisons["edema"].comparison == "DISAGREEMENT_ML_POSITIVE"
    # Disagreement must NEVER erase ML positive evidence
    assert syn.comparisons["edema"].ml_evidence.status == "POSITIVE"
    assert syn.comparisons["consolidation"].comparison == "DISAGREEMENT_AI_POSITIVE"
    assert syn.comparisons["atelectasis"].comparison == "AGREEMENT_NEGATIVE"
    assert syn.comparisons["pneumonia"].comparison == "ML_NEGATIVE_AI_UNCERTAIN"
    assert syn.comparisons["pneumothorax"].comparison == "SECONDARY_AI_UNAVAILABLE_FOR_FINDING"

    # Binary ResNet-18 strictly excluded from disease voting denominators!
    assert "original_resnet18" in syn.comparisons["cardiomegaly"].ml_evidence.excluded_models
    assert (
        syn.comparisons["cardiomegaly"].ml_evidence.excluded_models["original_resnet18"]
        == "binary_normal_abnormal_excluded_from_disease_voting"
    )
    assert "original_resnet18" not in syn.comparisons["cardiomegaly"].ml_evidence.eligible_models

    # External unmapped observation preserved safely outside 6-disease taxonomy
    assert len(syn.external_observations) == 1
    assert syn.external_observations[0].comparison == "UNMAPPED_FINDING"
    assert syn.external_observations[0].finding_id == "pleural_effusion"

    # Scenario B: ML positive + AI uncertain -> ML_POSITIVE_AI_UNCERTAIN
    ai_unc = ClinicalAIAnalysisResult(
        examination_id="ex_unc",
        assessment_id="assess_unc",
        provider_id="approved_enterprise_cxr",
        provider_type="APPROVED_CLINICAL_SAMD",
        model_version="v2",
        status="SUCCESS",
        findings=[ClinicalAIFindingObservation(raw_label="Cardiomegaly", status="UNCERTAIN", uncertainty="HIGH")],
        evaluated_finding_labels=["Cardiomegaly"],
    )
    syn_unc = hybrid_evidence_engine.evaluate("ex_unc", ml_resp, ai_unc)
    assert syn_unc.comparisons["cardiomegaly"].comparison == "ML_POSITIVE_AI_UNCERTAIN"

    # Scenario C: ML incomplete + AI complete -> ML_EVIDENCE_INCOMPLETE
    ml_fail_resp = _make_ml_response(ml_failed=True)
    syn_ml_fail = hybrid_evidence_engine.evaluate("ex_mlfail", ml_fail_resp, ai_ok)
    assert syn_ml_fail.execution_status == "ML_FAILED_AI_COMPLETE"
    assert syn_ml_fail.comparisons["cardiomegaly"].comparison == "ML_EVIDENCE_INCOMPLETE"
    assert syn_ml_fail.comparisons["pneumothorax"].comparison == "BOTH_UNAVAILABLE"

    # Scenario D: Both failed -> BOTH_FAILED & BOTH_UNAVAILABLE
    ai_fail = ClinicalAIAnalysisResult(
        examination_id="ex_both",
        assessment_id="a_fail",
        provider_id="disabled",
        provider_type="DISABLED",
        model_version="none",
        status="FAILED",
        error_code="PROVIDER_UNAVAILABLE",
        error_message="Down",
    )
    syn_both = hybrid_evidence_engine.evaluate("ex_both", ml_fail_resp, ai_fail)
    assert syn_both.execution_status == "BOTH_FAILED"
    assert syn_both.comparison_status == "COMPARISON_INCOMPLETE"
    assert syn_both.comparisons["cardiomegaly"].comparison == "BOTH_UNAVAILABLE"
    assert syn_both.overall_screening_status == "inconclusive"


def test_async_orchestration_partial_outage_idempotency_auth_encryption_and_endpoints(tmp_path, monkeypatch):
    # Redirect SQLite audit DB to temporary directory for clean isolation
    test_db = tmp_path / "hybrid_audit_test.db"
    monkeypatch.setattr(settings, "HYBRID_AUDIT_DB_PATH", test_db)
    test_store = HybridAuditStore(db_path=test_db)
    monkeypatch.setattr("backend.app.services.hybrid_orchestrator.hybrid_audit_store", test_store)
    monkeypatch.setattr("backend.app.api.v1.hybrid.hybrid_audit_store", test_store)
    monkeypatch.setattr(settings, "CLINICAL_AI_ALLOW_MOCK", True)

    client = TestClient(app)

    # 1. Fail-closed Auth check on protected routes
    unauth = client.get("/api/v1/hybrid/providers")
    assert unauth.status_code == 401

    clinician_tok, _ = issue_workstation_token("dr_mehta", "clinician")
    patient_tok_1, _ = issue_workstation_token("patient_a", "patient")
    patient_tok_2, _ = issue_workstation_token("patient_b", "patient")

    # 2. Sanitized provider registry leaks no credentials
    prov_resp = client.get(
        "/api/v1/hybrid/providers",
        headers={"Authorization": f"Bearer {clinician_tok}"},
    )
    assert prov_resp.status_code == 200
    prov_json = prov_resp.json()
    assert prov_json["clinical_ai_enabled"] is False
    assert "api_key" not in json.dumps(prov_json).lower()

    img_bytes = _sample_radiograph_bytes()

    # 3. Patient role blocked from invoking mock sandbox (403 Forbidden)
    patient_mock = client.post(
        "/api/v1/hybrid/examinations",
        headers={"Authorization": f"Bearer {patient_tok_1}"},
        files={"file": ("scan.png", img_bytes, "image/png")},
        data={"use_mock_sandbox": "true", "mock_scenario": "agreement"},
    )
    assert patient_mock.status_code == 403

    # 4. Clinician creates real examination with disabled clinical AI (default safe mode) & Idempotency-Key
    res1 = client.post(
        "/api/v1/hybrid/examinations",
        headers={
            "Authorization": f"Bearer {clinician_tok}",
            "Idempotency-Key": "idem-key-001",
        },
        files={"file": ("00000032_035.png", img_bytes, "image/png")},
        data={"image_source": "nih_chestxray14", "patient_identifier": "REAL_PATIENT_NAME_999"},
    )
    assert res1.status_code == 200
    body1 = res1.json()
    exam_id = body1["examination_id"]
    assert body1["execution_status"] == "ML_COMPLETE_AI_FAILED"
    assert body1["comparison_status"] == "COMPARISON_INCOMPLETE"
    assert body1["secondary_ai_result"]["status"] == "DISABLED"
    assert body1["ml_orchestration"]["models_succeeded"] == 5
    # Verify PHI minimization in persisted DB & encrypted payload at rest
    assert "REAL_PATIENT_NAME_999" not in json.dumps(body1)
    assert body1["patient_ref_hash"].startswith("pid_")

    # Duplicate Idempotency-Key returns same examination_id
    res2 = client.post(
        "/api/v1/hybrid/examinations",
        headers={
            "Authorization": f"Bearer {clinician_tok}",
            "Idempotency-Key": "idem-key-001",
        },
        files={"file": ("00000032_035.png", img_bytes, "image/png")},
        data={"image_source": "nih_chestxray14"},
    )
    assert res2.status_code == 200
    assert res2.json()["examination_id"] == exam_id
    assert res2.json()["idempotent_replay"] is True

    # Verify encrypted SQLite blob cannot be read as plaintext JSON
    with sqlite3.connect(str(test_db)) as conn:
        raw_row = conn.execute(
            "SELECT encrypted_payload, patient_ref_hash FROM hybrid_examinations WHERE examination_id=?",
            (exam_id,),
        ).fetchone()
        assert b"Cardiomegaly" not in raw_row[0]
        assert raw_row[1] == minimize_patient_identifier("REAL_PATIENT_NAME_999")

    # 5. Simulated provider timeout/outage preserves full ML pipeline output intact!
    outage_res = client.post(
        "/api/v1/hybrid/examinations",
        headers={"Authorization": f"Bearer {clinician_tok}"},
        files={"file": ("00000032_035.png", img_bytes, "image/png")},
        data={"image_source": "nih_chestxray14", "use_mock_sandbox": "true", "mock_scenario": "timeout"},
    )
    assert outage_res.status_code == 200
    outage_body = outage_res.json()
    assert outage_body["execution_status"] == "ML_COMPLETE_AI_FAILED"
    assert outage_body["secondary_ai_result"]["status"] == "TIMEOUT"
    assert outage_body["ml_orchestration"]["models_succeeded"] == 5
    assert outage_body["hybrid_evidence"]["comparisons"]["cardiomegaly"]["ml_evidence"]["status"] == "POSITIVE"

    # 6. Examination-level authorization & clinical review flow
    pat_create = client.post(
        "/api/v1/hybrid/examinations",
        headers={"Authorization": f"Bearer {patient_tok_1}"},
        files={"file": ("pat1.png", img_bytes, "image/png")},
        data={"generate_cam": "false"},
    )
    assert pat_create.status_code == 200
    pat_exam_id = pat_create.json()["examination_id"]

    # Patient B forbidden from reading Patient A's scan
    cross_read = client.get(
        f"/api/v1/hybrid/examinations/{pat_exam_id}",
        headers={"Authorization": f"Bearer {patient_tok_2}"},
    )
    assert cross_read.status_code == 403

    # Patient forbidden from completing clinical review
    pat_review = client.post(
        f"/api/v1/hybrid/examinations/{pat_exam_id}/review",
        headers={"Authorization": f"Bearer {patient_tok_1}"},
        json={"review_notes": "Attempt"},
    )
    assert pat_review.status_code == 403

    # Clinician completes review
    clin_review = client.post(
        f"/api/v1/hybrid/examinations/{pat_exam_id}/review",
        headers={"Authorization": f"Bearer {clinician_tok}"},
        json={"review_notes": "Verified clinically."},
    )
    assert clin_review.status_code == 200
    assert clin_review.json()["review_status"] == "REVIEW_COMPLETED"

    # Owner deletes record cleanly
    del_resp = client.delete(
        f"/api/v1/hybrid/examinations/{pat_exam_id}",
        headers={"Authorization": f"Bearer {patient_tok_1}"},
    )
    assert del_resp.status_code == 200
    assert client.get(
        f"/api/v1/hybrid/examinations/{pat_exam_id}",
        headers={"Authorization": f"Bearer {patient_tok_1}"},
    ).status_code == 404


def test_research_validation_benchmark_4_arms_and_patient_leakage_guard():
    records = [
        {"patient_id": "P1", "disease": "Cardiomegaly", "y_true": 1, "ml_positive": 1, "ml_prob": 0.91, "ai_supports": 1, "subgroup": "PA"},
        {"patient_id": "P2", "disease": "Cardiomegaly", "y_true": 0, "ml_positive": 1, "ml_prob": 0.88, "ai_supports": 0, "subgroup": "AP"},
        {"patient_id": "P3", "disease": "Cardiomegaly", "y_true": 0, "ml_positive": 0, "ml_prob": 0.12, "ai_supports": 0, "subgroup": "PA"},
        {"patient_id": "P4", "disease": "Edema", "y_true": 1, "ml_positive": 1, "ml_prob": 0.95, "ai_supports": 0, "subgroup": "AP"},
        {"patient_id": "P5", "disease": "Edema", "y_true": 0, "ml_positive": 0, "ml_prob": 0.08, "ai_supports": 0, "subgroup": "PA"},
    ]
    out = evaluate_four_arm_hybrid_study(records, dev_patient_ids=["DEV_1", "DEV_2"], n_bootstrap=30)
    assert out["n_records"] == 5
    assert out["n_unique_patients"] == 5
    assert "ml_only" in out["arms"]
    assert "agreement_only" in out["arms"]
    assert "full_hybrid_policy" in out["arms"]
    assert out["arms"]["agreement_only"]["metrics"]["fp"] == 0
    assert out["arms"]["ml_only"]["metrics"]["fp"] == 1
    assert out["research_question_tradeoff"]["agreement_vs_ml_fpr_delta"] is not None

    with pytest.raises(ValueError):
        enforce_patient_level_separation(["P1", "P_DEV"], ["P1", "P2"])
