import os
import pytest
from unittest.mock import MagicMock, patch
from fastapi.testclient import TestClient

# Ensure environment variables are set before importing app
os.environ["GEMINI_API_KEY"] = "fake_key"
os.environ["GOOGLE_API_KEY"] = "fake_key"

from lida.web.app import app

client = TestClient(app)

# The HTTP API is mounted under this prefix (see app.mount("/api/v1", api)).
API = "/api/v1"


@pytest.fixture
def mock_lida():
    with patch("lida.web.runtime.lida") as mock:
        # Visualization
        mock.visualize.return_value = [{"raster": "base64encoded", "spec": {}, "status": True}]

        # Goals
        mock_goal = MagicMock()
        mock_goal.question = "Test Question"
        mock_goal.visualization = "bar chart"
        mock_goal.rationale = "rationale"
        mock_goal.index = 0
        mock.goals.return_value = [mock_goal]

        # Summary
        mock_summary = MagicMock()
        mock_summary.name = "test_data.csv"
        mock_summary.file_name = "test_data.csv"
        mock_summary.dataset_description = "desc"
        mock_summary.fields = []
        mock_summary.field_names = ["col1"]
        mock.summarize.return_value = mock_summary

        yield mock


@pytest.fixture
def mock_textgen():
    with patch("lida.web.runtime.textgen") as mock:
        mock_response = MagicMock()
        mock_response.text = ["Generated text"]
        mock.generate.return_value = mock_response
        yield mock


def test_list_models():
    """Test the /models endpoint"""
    response = client.get(f"{API}/models")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] is True
    assert "data" in data


def test_generate_text(mock_textgen):
    """Test text generation endpoint"""
    payload = {
        "n": 1,
        "temperature": 0.5,
        "model": "gemini-3-flash-preview",
        "provider": "google",
    }
    response = client.post(f"{API}/text/generate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] is True
    assert "completions" in data


def test_visualize_goals(mock_lida):
    """Test goal generation"""
    payload = {
        "summary": {
            "name": "test_data.csv",
            "file_name": "test_data.csv",
            "dataset_description": "A test dataset",
            "fields": [],
            "field_names": ["col1", "col2"],
        },
        "n": 2,
        "textgen_config": {
            "n": 1,
            "temperature": 0,
            "model": "gemini-3-flash-preview",
            "provider": "google",
        },
    }
    response = client.post(f"{API}/goal", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["status"] is True
    assert len(data["data"]) > 0


def test_visualize_data(mock_lida):
    """Test visualization generation"""
    payload = {
        "summary": {
            "name": "test_data.csv",
            "file_name": "test_data.csv",
            "dataset_description": "A test dataset",
            "fields": [],
            "field_names": ["col1", "col2"],
        },
        "goal": {
            "question": "What is the distribution of col1?",
            "visualization": "histogram",
            "rationale": "To see the spread",
            "index": 0,
        },
        "library": "seaborn",
        "textgen_config": {
            "n": 1,
            "model": "gemini-3-flash-preview",
            "provider": "google",
        },
    }
    response = client.post(f"{API}/visualize", json=payload)
    assert response.status_code == 200
    # app.py returns {"status": True, "charts": ...}
    data = response.json()
    assert data["status"] is True
    assert "charts" in data


def test_summarize_upload(tmp_path, mock_lida):
    """Test file upload summarization"""
    # Create a dummy CSV file
    d = tmp_path / "data.csv"
    d.write_text("col1,col2\n1,2\n3,4")

    with open(d, "rb") as f:
        # The endpoint expects 'file' in multipart/form-data
        response = client.post(f"{API}/summarize", files={"file": ("data.csv", f, "text/csv")})

    assert response.status_code == 200
    data = response.json()
    assert data["status"] is True
    assert "summary" in data
