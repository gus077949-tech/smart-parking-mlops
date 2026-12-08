import os
from pathlib import Path

import cv2
from celery import Celery

from src.api.detector import ParkingDetector

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

celery_app = Celery("parking_worker", broker=REDIS_URL, backend=REDIS_URL)
_detector = None

def get_detector() -> ParkingDetector:
    global _detector
    if _detector is None:
        _detector = ParkingDetector("models/best.onnx")
    return _detector

@celery_app.task(name="analyze_parking_video")
def analyze_parking_video_task(video_path: str, zone_id: str, max_capacity: int) -> dict:
    """Нарезает видео по 1 кадру в секунду и считает динамику свободных мест."""
    detector = get_detector()
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise ValueError(f"Не удалось открыть видеофайл: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    frame_step = max(1, int(round(fps)))  # Берем 1 кадр каждую секунду

    timeline = []
    frame_idx = 0
    processed_frames = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % frame_step == 0:
            raw_free, inf_ms = detector.predict_free_spots(frame)
            free_spots = min(raw_free, max_capacity)
            second = int(frame_idx / fps)
            timeline.append({
                "second": second,
                "free_spots": free_spots,
                "occupied_spots": max_capacity - free_spots,
                "inference_ms": round(inf_ms, 1)
            })
            processed_frames += 1

        frame_idx += 1

    cap.release()
    # Удаляем временный видеофайл после анализа
    Path(video_path).unlink(missing_ok=True)

    avg_free = round(sum(x["free_spots"] for x in timeline) / len(timeline), 1) if timeline else 0
    return {
        "zone_id": zone_id,
        "max_capacity": max_capacity,
        "processed_seconds": processed_frames,
        "average_free_spots": avg_free,
        "timeline": timeline
    }

@celery_app.task(name="analyze_parking_batch")
def analyze_parking_batch_task(image_paths: list[str], zone_id: str, max_capacity: int) -> dict:
    """Фоновая обработка пакета изображений (до 50 кадров) через Celery."""
    detector = get_detector()
    results = []

    for idx, img_path in enumerate(image_paths):
        frame = cv2.imread(img_path)
        if frame is not None:
            raw_free, inf_ms = detector.predict_free_spots(frame)
            free_spots = min(raw_free, max_capacity)
            results.append({
                "frame_index": idx + 1,
                "filename": Path(img_path).name,
                "free_spots": free_spots,
                "occupied_spots": max_capacity - free_spots,
                "inference_ms": round(inf_ms, 1)
            })
        Path(img_path).unlink(missing_ok=True)

    avg_free = round(sum(r["free_spots"] for r in results) / len(results), 1) if results else 0
    return {
        "zone_id": zone_id,
        "max_capacity": max_capacity,
        "processed_images": len(results),
        "average_free_spots": avg_free,
        "items": results
    }
