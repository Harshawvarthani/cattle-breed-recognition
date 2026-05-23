import pytest
import os
from unittest.mock import patch, MagicMock

def test_breeds_list():
    from src.ensemble import BREEDS
    assert len(BREEDS) == 6
    assert "gir" in BREEDS
    assert "murrah_buffalo" in BREEDS

def test_ensemble_returns_required_keys():
    with patch("src.ensemble.load_cnn_model") as mock_cnn, \
         patch("src.ensemble.load_yolo_model") as mock_yolo, \
         patch("src.ensemble.ask_openai_vision") as mock_openai:

        mock_cnn.return_value   = MagicMock()
        mock_yolo.return_value  = None
        mock_openai.return_value = {
            "breed": "gir", "confidence": 0.9, "reason": "test"
        }

        from src.ensemble import ensemble_predict
        with patch("src.ensemble.get_cnn_probs") as mock_probs:
            mock_probs.return_value = {
                "gir": 0.8, "murrah_buffalo": 0.05,
                "sahiwal": 0.05, "nili_ravi": 0.04,
                "tharparkar": 0.03, "surti_buffalo": 0.03
            }
            result = ensemble_predict("test.jpg", use_openai=False)

        assert "breed"      in result
        assert "confidence" in result
        assert "all_scores" in result

def test_api_root():
    from fastapi.testclient import TestClient
    from api.main import app
    client   = TestClient(app)
    response = client.get("/")
    assert response.status_code == 200

def test_api_breeds():
    from fastapi.testclient import TestClient
    from api.main import app
    client   = TestClient(app)
    response = client.get("/breeds")
    assert response.status_code == 200
    assert "breeds" in response.json()