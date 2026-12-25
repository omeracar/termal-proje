import json
import sys
import types

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.main import app
from app.services.yolo_detector import YoloPersonDetector


@pytest.fixture
def http_client():
    return TestClient(app)


class _FakeTensor:
    def __init__(self, value):
        self.value = value

    def cpu(self):
        return self

    def numpy(self):
        return np.asarray(self.value)

    def item(self):
        return float(self.value)


class _FakeBox:
    def __init__(self, xyxy, confidence):
        self.xyxy = [_FakeTensor(xyxy)]
        self.conf = [_FakeTensor(confidence)]


class _FakeModel:
    def __init__(self):
        self.kwargs = None
        self.source = None

    def predict(self, **kwargs):
        self.kwargs = kwargs
        self.source = kwargs["source"]
        return [types.SimpleNamespace(boxes=[
            _FakeBox([10.2, 20.4, 70.8, 90.6], 0.91),
            _FakeBox([-10, -5, 200, 200], 0.73),
        ])]


def test_yolo_detector_converts_gray_to_three_channel_and_formats_boxes(monkeypatch):
    model = _FakeModel()
    monkeypatch.setitem(sys.modules, "ultralytics", types.SimpleNamespace(YOLO=lambda _: model))
    detector = YoloPersonDetector()
    detector.model_name = "mock.pt"

    gray = np.arange(100 * 120, dtype=np.uint8).reshape(100, 120)
    result = detector.detect(gray)

    assert model.source.shape == (100, 120, 3)
    assert np.array_equal(model.source[:, :, 0], model.source[:, :, 2])
    assert model.kwargs["classes"] == [0]
    assert result[0]["x"] == 10 and result[0]["y"] == 20
    assert result[0]["w"] == 61 and result[0]["h"] == 71
    assert result[0]["confidence"] == pytest.approx(0.91)
    # Out-of-frame coordinates are clipped to the image dimensions.
    assert result[1]["x"] == 0 and result[1]["y"] == 0
    assert result[1]["x"] + result[1]["w"] == 120
    assert result[1]["y"] + result[1]["h"] == 100


def test_yolo_detector_rejects_non_gray_or_non_uint8_input():
    detector = YoloPersonDetector()
    with pytest.raises(ValueError):
        detector.detect(np.zeros((20, 20, 3), dtype=np.uint8))
    with pytest.raises(ValueError):
        detector.detect(np.zeros((20, 20), dtype=np.uint16))


def test_annotation_api_saves_yolo_labels_and_empty_negative_image(http_client, tmp_path, monkeypatch):
    http = http_client
    monkeypatch.setenv("YOLO_DATASET_DIR", str(tmp_path / "dataset"))

    image = np.zeros((100, 80), dtype=np.uint16)
    image[20:70, 20:50] = 45000
    ok, encoded = cv2.imencode(".png", image)
    assert ok

    response = http.post(
        "/api/v1/annotations",
        files={"file": ("thermal.png", encoded.tobytes(), "image/png")},
        data={"boxes": json.dumps([{"x": 20, "y": 20, "w": 30, "h": 50}]), "reviewed": "true", "group_id": "session_a"},
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    root = tmp_path / "dataset"
    image_path = root / "images" / "all" / f'{payload["id"]}.png'
    label_path = root / "labels" / "all" / f'{payload["id"]}.txt'
    group_path = root / "groups" / "all" / (payload["id"] + ".txt")
    assert image_path.exists() and label_path.exists() and group_path.exists()
    assert group_path.read_text() == "session_a"
    fields = label_path.read_text().strip().split()
    assert fields[0] == "0"
    assert [float(value) for value in fields[1:]] == pytest.approx([0.4375, 0.45, 0.375, 0.5])

    empty = http.post(
        "/api/v1/annotations",
        files={"file": ("empty.png", encoded.tobytes(), "image/png")},
        data={"boxes": "[]", "reviewed": "true"},
    )
    assert empty.status_code == 200, empty.text
    assert empty.json()["negative_image"] is True
    empty_label = root / "labels" / "all" / f'{empty.json()["id"]}.txt'
    assert empty_label.exists() and empty_label.read_text() == ""
    status = http.get("/api/v1/annotations/status")
    assert status.status_code == 200
    assert status.json()["image_count"] == 2
    assert status.json()["group_count"] == 2


def test_annotation_api_rejects_out_of_bounds_box(http_client, tmp_path, monkeypatch):
    http = http_client
    monkeypatch.setenv("YOLO_DATASET_DIR", str(tmp_path / "dataset"))
    image = np.zeros((40, 60), dtype=np.uint8)
    ok, encoded = cv2.imencode(".png", image)
    assert ok
    response = http.post(
        "/api/v1/annotations",
        files={"file": ("thermal.png", encoded.tobytes(), "image/png")},
        data={"boxes": json.dumps([{"x": 50, "y": 10, "w": 20, "h": 10}]), "reviewed": "true"},
    )
    assert response.status_code == 422
