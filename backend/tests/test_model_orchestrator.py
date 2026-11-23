"""
LungVision AI 3.0 — Model Orchestrator and Consensus Engine Tests.
Verifies multi-model discovery, fault isolation, consensus agreement calculation, and 14-disease panel mapping.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.config import BASE_DIR
from backend.app.main import app
from backend.app.services.model_orchestrator import model_orchestrator
from backend.app.services.consensus_engine import consensus_engine, CANONICAL_14_DISEASES


SAMPLE_IMAGE_PATH = BASE_DIR / "sample data" / "00022883_008.png"


@pytest.fixture
def sample_image_bytes():
    assert SAMPLE_IMAGE_PATH.exists(), f"Sample image missing at {SAMPLE_IMAGE_PATH}"
    with open(SAMPLE_IMAGE_PATH, "rb") as f:
        return f.read()


def test_consensus_engine_all_14_diseases():
    """Verify that ConsensusEngine always returns all 14 canonical diseases."""
    # Test empty dict
    matrix, summary = consensus_engine.compute_consensus({})
    assert len(matrix) == 14
    for d in CANONICAL_14_DISEASES:
        assert d in matrix
        assert matrix[d].consensus_status == "NOT_EVALUATED"
    assert summary.normal_study_probability > 0.0


def test_model_orchestrator_execution(sample_image_bytes):
    """Verify end-to-end execution of orchestrator on real sample radiograph."""
    res = model_orchestrator.orchestrate(
        sample_image_bytes,
        image_source="unknown",
        operating_point="operating_point_A_f1_optimal"
    )

    assert res.models_executed >= 5
    assert res.models_succeeded >= 3
    assert "lungvision_phase7_msd121_224_direct" in res.model_results
    assert res.model_results["lungvision_phase7_msd121_224_direct"].status == "SUCCESS"

    # Verify 14-disease consensus matrix
    assert len(res.consensus_matrix) == 14
    for d in CANONICAL_14_DISEASES:
        assert d in res.consensus_matrix

    # Verify study summaries
    assert res.summary.patient_friendly_summary != ""
    assert res.summary.doctor_technical_summary != ""
    assert 0.0 <= res.summary.normal_study_probability <= 1.0


def test_api_orchestrate_endpoint(sample_image_bytes):
    """Verify HTTP POST /api/v1/xray/orchestrate returns HTTP 200 with complete schema."""
    client = TestClient(app)
    response = client.post(
        "/api/v1/xray/orchestrate",
        files={"file": ("test.png", sample_image_bytes, "image/png")},
        data={"image_source": "nih_chestxray14", "operating_point": "operating_point_A_f1_optimal"}
    )
    assert response.status_code == 200, response.text
    data = response.json()
    assert "consensus_matrix" in data
    assert "model_results" in data
    assert "summary" in data
    assert len(data["consensus_matrix"]) == 14
