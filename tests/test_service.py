from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from src.api.detector import ParkingDetector
from src.api.main import API_KEY, app
from src.api.schemas import FramePredictionResponse, TaskStatusResponse, VideoTaskResponse
from src.api.worker import analyze_parking_batch_task, analyze_parking_video_task

client = TestClient(app)
AUTH_HEADERS = {"X-API-Key": API_KEY}


def create_dummy_image_bytes(brightness: int = 120) -> bytes:
    img = np.full((640, 640, 3), brightness, dtype=np.uint8)
    _, encoded = cv2.imencode(".jpg", img)
    return encoded.tobytes()


# --- 1. Системные и инфраструктурные тесты ---
def test_01_health_check():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"


def test_02_metrics_endpoint():
    resp = client.get("/metrics")
    assert resp.status_code == 200
    assert "parking_requests_total" in resp.text


def test_03_get_parking_zones():
    resp = client.get("/api/v1/zones")
    assert resp.status_code == 200
    assert "north_entrance" in resp.json()


# --- 2. Тесты безопасности (API Key) ---
def test_04_security_missing_api_key():
    img_bytes = create_dummy_image_bytes()
    resp = client.post(
        "/api/v1/parking/north_entrance/predict-frame",
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 401


def test_05_security_invalid_api_key():
    img_bytes = create_dummy_image_bytes()
    resp = client.post(
        "/api/v1/parking/north_entrance/predict-frame",
        headers={"X-API-Key": "wrong-hacker-key"},
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 401


def test_06_security_batch_unauthorized():
    resp = client.post("/api/v1/parking/north_entrance/analyze-batch")
    assert resp.status_code == 401


# --- 3. Интеграционные тесты API и бизнес-логики ---
def test_07_predict_frame_success_and_sla():
    img_bytes = create_dummy_image_bytes()
    client.post(
        "/api/v1/parking/north_entrance/predict-frame",
        headers=AUTH_HEADERS,
        files={"file": ("warmup.jpg", img_bytes, "image/jpeg")},
    )
    resp = client.post(
        "/api/v1/parking/north_entrance/predict-frame",
        headers=AUTH_HEADERS,
        files={"file": ("test.jpg", img_bytes, "image/jpeg")},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["occupied_spots"] + data["free_spots"] == data["max_capacity"]
    assert data["inference_time_ms"] < 200.0


def test_08_predict_frame_unknown_zone():
    resp = client.post(
        "/api/v1/parking/non_existent_zone/predict-frame",
        headers=AUTH_HEADERS,
        files={"file": ("test.jpg", create_dummy_image_bytes(), "image/jpeg")},
    )
    assert resp.status_code == 404


def test_09_predict_frame_invalid_image():
    resp = client.post(
        "/api/v1/parking/north_entrance/predict-frame",
        headers=AUTH_HEADERS,
        files={"file": ("bad.txt", b"corrupted", "text/plain")},
    )
    assert resp.status_code == 400


@patch("src.api.main.analyze_parking_batch_task.delay")
def test_10_analyze_batch_enqueue(mock_delay):
    mock_delay.return_value = MagicMock(id="mock-batch-task-123")
    files = [("files", ("1.jpg", create_dummy_image_bytes(), "image/jpeg"))]
    resp = client.post("/api/v1/parking/north_entrance/analyze-batch", headers=AUTH_HEADERS, files=files)
    assert resp.status_code == 200
    assert resp.json()["task_id"] == "mock-batch-task-123"


@patch("src.api.main.analyze_parking_video_task.delay")
def test_11_analyze_video_enqueue(mock_delay):
    mock_delay.return_value = MagicMock(id="mock-video-task-456")
    resp = client.post(
        "/api/v1/parking/north_entrance/analyze-video",
        headers=AUTH_HEADERS,
        files={"file": ("cam.mp4", b"fake-video-bytes", "video/mp4")},
    )
    assert resp.status_code == 200
    assert resp.json()["task_id"] == "mock-video-task-456"


@patch("src.api.main.AsyncResult")
def test_12_get_task_status_success(mock_async):
    mock_res = MagicMock()
    mock_res.status = "SUCCESS"
    mock_res.ready.return_value = True
    mock_res.result = {"processed_images": 5}
    mock_async.return_value = mock_res
    resp = client.get("/api/v1/tasks/mock-task-id", headers=AUTH_HEADERS)
    assert resp.status_code == 200
    assert resp.json()["status"] == "SUCCESS"


# --- 4. Unit-тесты детектора, схем и воркера ---
def test_13_detector_missing_model_error():
    with pytest.raises(FileNotFoundError):
        ParkingDetector(model_path="models/does_not_exist.onnx")


def test_14_pydantic_schemas_validation():
    frame_resp = FramePredictionResponse(
        zone_id="north_entrance",
        zone_name="Северный вход",
        max_capacity=150,
        free_spots=30,
        occupied_spots=120,
        occupancy_percent=80.0,
        status="Есть свободные места",
        inference_time_ms=25.5,
    )
    assert frame_resp.free_spots == 30
    task_resp = VideoTaskResponse(task_id="abc", status="PENDING", message="ok")
    assert task_resp.status == "PENDING"
    status_resp = TaskStatusResponse(task_id="abc", status="SUCCESS", result={"ok": True})
    assert status_resp.result["ok"] is True


def test_15_worker_batch_task_direct():
    from pathlib import Path

    img_path = Path("data/processed/uploads/test_sample_unit.jpg")
    img_path.parent.mkdir(parents=True, exist_ok=True)
    img_path.write_bytes(create_dummy_image_bytes())
    res = analyze_parking_batch_task([str(img_path)], "north_entrance", 150)
    assert res["processed_images"] == 1
    assert not img_path.exists()

def test_16_worker_video_task_direct(tmp_path):
    vid_path = tmp_path / "sample.mp4"
    out = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), 1, (640, 640))
    out.write(np.zeros((640, 640, 3), dtype=np.uint8))
    out.release()
    res = analyze_parking_video_task(str(vid_path), "north_entrance", 150)
    assert res["processed_seconds"] >= 1
    assert not vid_path.exists()
