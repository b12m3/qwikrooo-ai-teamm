
import cv2
import numpy as np
import pytest

from fastapi.testclient import TestClient
from unittest.mock import patch

from api.main import app


client = TestClient(app)


@pytest.fixture
def valid_image():
    image = np.zeros((200, 200, 3), dtype=np.uint8)

    success, encoded_image = cv2.imencode(".jpg", image)

    assert success

    return encoded_image.tobytes()


def test_health_check():

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


@patch("api.main.extract_embedding")
def test_face_enrollment(mock_extract, valid_image):

    mock_extract.return_value = np.ones(512, dtype=np.float32)

    response = client.post(
        "/face/enroll",
        files={
            "file": (
                "test.jpg",
                valid_image,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["embedding_size"] == 512


@patch("api.main.verify_driver")
def test_face_verification(mock_verify, valid_image):

    mock_verify.return_value = {
        "verified": True,
        "similarity": 0.85,
        "threshold": 0.70
    }

    response = client.post(
        "/face/verify",
        files={
            "file": (
                "test.jpg",
                valid_image,
                "image/jpeg"
            )
        },
        data={
            "reference_embedding": str([0.1] * 512),
            "threshold": "0.70"
        }
    )

    assert response.status_code == 200
    assert response.json()["success"] is True
    assert response.json()["verified"] is True


def test_invalid_image():

    response = client.post(
        "/face/enroll",
        files={
            "file": (
                "invalid.jpg",
                b"not an image",
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 400


def test_large_image():

    large_image = b"x" * (5 * 1024 * 1024 + 1)

    response = client.post(
        "/face/enroll",
        files={
            "file": (
                "large.jpg",
                large_image,
                "image/jpeg"
            )
        }
    )

    assert response.status_code == 413


def test_invalid_reference_embedding(valid_image):

    response = client.post(
        "/face/verify",
        files={
            "file": (
                "test.jpg",
                valid_image,
                "image/jpeg"
            )
        },
        data={
            "reference_embedding": "0.1,0.2,0.3",
            "threshold": "0.70"
        }
    )

    assert response.status_code == 422
