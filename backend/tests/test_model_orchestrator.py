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


"""
LungVision AI 3.1.2 — Model Orchestrator and Consensus Engine Tests.
Verifies multi-model discovery, fault isolation, capability-driven consensus calculation,
exclusion of unsupported diseases (zero NOT_EVALUATED rows), and binary model exclusion from disease denominators.
"""

from pathlib import Path
import pytest
from fastapi.testclient import TestClient

from backend.app.config import BASE_DIR
from backend.app.core.model_registry import EXPECTED_6_DISEASES
from backend.app.main import app
from backend.app.schemas.xray import DiseasePrediction, OrchestratedModelResult
from backend.app.services.model_orchestrator import model_orchestrator
from backend.app.services.consensus_engine import consensus_engine, CANONICAL_14_DISEASES, SUPPORTED_DISEASES


SAMPLE_IMAGE_PATH = BASE_DIR / "sample data" / "00022883_008.png"


@pytest.fixture
def sample_image_bytes():
    assert SAMPLE_IMAGE_PATH.exists(), f"Sample image missing at {SAMPLE_IMAGE_PATH}"
    with open(SAMPLE_IMAGE_PATH, "rb") as f:
        return f.read()


def test_consensus_engine_empty():
    """Verify that ConsensusEngine returns empty consensus matrix when no models are evaluated."""
    matrix, summary = consensus_engine.compute_consensus({})
    assert len(matrix) == 0
    assert summary.normal_study_probability > 0.0


def test_consensus_engine_supported_diseases_only():
    """Verify that ConsensusEngine returns only supported diseases and zero NOT_EVALUATED items."""
    mock_predictions = {
        d: DiseasePrediction(
            probability=0.75 if d == "Cardiomegaly" else 0.10,
            threshold=0.50,
            experimental_flag=d == "Cardiomegaly",
            is_above_threshold=d == "Cardiomegaly",
            classification_status="POSITIVE" if d == "Cardiomegaly" else "NEGATIVE",
            margin=0.25 if d == "Cardiomegaly" else 0.40
        )
        for d in EXPECTED_6_DISEASES
    }

    mock_multilabel = {
        "model_a": OrchestratedModelResult(
            model_id="model_a",
            display_name="Model A",
            architecture="MultiScaleDenseNet121",
            parameters=8000000,
            status="SUCCESS",
            latency_ms=25.0,
            model_type="MULTILABEL_DISEASE_CLASSIFIER",
            is_consensus_eligible=True,
            supported_diseases=EXPECTED_6_DISEASES,
            predictions=mock_predictions
        ),
        "model_b": OrchestratedModelResult(
            model_id="model_b",
            display_name="Model B",
            architecture="DenseNet121",
            parameters=7000000,
            status="SUCCESS",
            latency_ms=22.0,
            model_type="MULTILABEL_DISEASE_CLASSIFIER",
            is_consensus_eligible=True,
            supported_diseases=EXPECTED_6_DISEASES,
            predictions=mock_predictions
        )
    }

    matrix, summary = consensus_engine.compute_consensus(mock_multilabel)

    # Exactly 6 evaluated diseases
    assert len(matrix) == 6
    for d in EXPECTED_6_DISEASES:
        assert d in matrix
        # Zero NOT_EVALUATED rows
        assert matrix[d].consensus_status != "NOT_EVALUATED"

    # Cardiomegaly should have 2/2 agreement
    assert matrix["Cardiomegaly"].positive_models_count == 2
    assert matrix["Cardiomegaly"].eligible_models_count == 2
    assert matrix["Cardiomegaly"].agreement_score == 1.0
    assert matrix["Cardiomegaly"].consensus_status == "PRIMARY_CONSENSUS"


def test_binary_exclusion_from_disease_consensus():
    """Verify that binary Normal/Abnormal models are excluded from individual disease consensus denominators."""
    mock_predictions = {
        d: DiseasePrediction(
            probability=0.20,
            threshold=0.50,
            experimental_flag=False,
            is_above_threshold=False,
            classification_status="NEGATIVE",
            margin=0.30
        )
        for d in EXPECTED_6_DISEASES
    }

    mock_results = {
        "multi_1": OrchestratedModelResult(
            model_id="multi_1",
            display_name="Multi-Label 1",
            architecture="MultiScaleDenseNet121",
            parameters=8000000,
            status="SUCCESS",
            latency_ms=20.0,
            model_type="MULTILABEL_DISEASE_CLASSIFIER",
            is_consensus_eligible=True,
            supported_diseases=EXPECTED_6_DISEASES,
            predictions=mock_predictions
        ),
        "binary_1": OrchestratedModelResult(
            model_id="binary_1",
            display_name="Binary ResNet18",
            architecture="ResNet18",
            parameters=11000000,
            status="SUCCESS",
            latency_ms=10.0,
            model_type="BINARY_NORMAL_ABNORMAL_CLASSIFIER",
            is_consensus_eligible=False,
            supported_diseases=[],
            binary_classification="Abnormal",
            binary_probability=0.88
        )
    }

    matrix, summary = consensus_engine.compute_consensus(mock_results)

    for d in EXPECTED_6_DISEASES:
        assert d in matrix
        # Denominator must ONLY include multi_1 (eligible_models_count == 1, not 2)
        assert matrix[d].eligible_models_count == 1
        assert "binary_1" not in matrix[d].contributing_models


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

    # Verify evaluated diseases: only supported diseases are present
    assert len(res.consensus_matrix) == len(EXPECTED_6_DISEASES)
    for d in EXPECTED_6_DISEASES:
        assert d in res.consensus_matrix
        assert res.consensus_matrix[d].consensus_status != "NOT_EVALUATED"

    # Unsupported categories must NOT be in consensus matrix
    for d in CANONICAL_14_DISEASES:
        if d not in EXPECTED_6_DISEASES:
            assert d not in res.consensus_matrix

    # Verify excluded capabilities contract
    assert len(res.excluded_capabilities) == 8
    excluded_names = [item["disease"] for item in res.excluded_capabilities]
    for d in ["Infiltration", "Effusion", "Nodule", "Mass", "Emphysema", "Fibrosis", "Pleural_Thickening", "Hernia"]:
        assert d in excluded_names

    # Verify model summary
    assert res.model_summary is not None
    assert res.model_summary["evaluated_pathologies_count"] == 6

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
    assert "evaluated_diseases" in data
    assert "excluded_capabilities" in data
    assert len(data["consensus_matrix"]) == 6
    assert len(data["evaluated_diseases"]) == 6
    assert len(data["excluded_capabilities"]) == 8
