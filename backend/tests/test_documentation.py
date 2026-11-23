import pytest
from fastapi.testclient import TestClient
from backend.app.main import app

@pytest.fixture
def client():
    return TestClient(app)


def test_list_documentation_library(client):
    """Verifies that repository documents are discovered and categorized."""
    resp = client.get("/api/v1/documentation")
    assert resp.status_code == 200
    data = resp.json()
    assert "total_documents" in data
    assert data["total_documents"] > 0
    assert "categories" in data
    assert len(data["categories"]) > 0
    assert "documents" in data
    assert len(data["documents"]) > 0

    first = data["documents"][0]
    assert "id" in first
    assert "title" in first
    assert "relative_path" in first
    assert "category" in first


def test_get_document_content(client):
    """Verifies fetching content of a valid repository document."""
    resp = client.get("/api/v1/documentation/document?path=backend/ARCHITECTURE.md")
    assert resp.status_code == 200
    data = resp.json()
    assert data["filename"] == "ARCHITECTURE.md"
    assert "content" in data
    assert len(data["content"]) > 100
    assert data["word_count"] > 20


def test_documentation_path_traversal_prevention(client):
    """Verifies security check preventing directory traversal outside repository."""
    resp = client.get("/api/v1/documentation/document?path=../../../../windows/system32/calc.exe")
    assert resp.status_code in (403, 404)
