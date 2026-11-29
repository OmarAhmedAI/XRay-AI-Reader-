
from fastapi.testclient import TestClient
from app.main import app


def test_predict_valid_image():
    with TestClient(app) as client:
        with open("tests/sample_xray.jpg", "rb") as image:
            response = client.post(
                "/predict",
                files={"file": ("sample_xray.jpg", image, "image/jpeg")}
            )

    assert response.status_code == 200

    data = response.json()

    assert data["predicted_class"] in ["fractured", "not fractured"]
    assert 0 <= data["fracture_probability"] <= 1
    assert "disclaimer" in data
    assert "safety_message" in data
    assert "class_probabilities" in data


def test_predict_empty_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("empty.jpg", b"", "image/jpeg")}
        )

    assert response.status_code == 400


def test_predict_invalid_file():
    with TestClient(app) as client:
        response = client.post(
            "/predict",
            files={"file": ("invalid.jpg", b"not an image", "image/jpeg")}
        )

    assert response.status_code == 400
