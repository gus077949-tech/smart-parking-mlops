import os
import shutil
import uuid
from pathlib import Path

import cv2
import numpy as np
import yaml
from celery.result import AsyncResult
from fastapi import Depends, FastAPI, File, HTTPException, Security, UploadFile
from fastapi.security import APIKeyHeader
from prometheus_client import make_asgi_app

from src.api.detector import ParkingDetector
from src.api.schemas import FramePredictionResponse, TaskStatusResponse, VideoTaskResponse
from src.api.worker import analyze_parking_batch_task, analyze_parking_video_task, celery_app

app = FastAPI(
    title="Smart Parking Analytics API",
    description="Сервис мониторинга свободных парковочных мест у ТЦ (YOLOv8 ONNX + Celery)",
    version="1.0.0",
)

app.mount("/metrics", make_asgi_app())

API_KEY = os.getenv("API_KEY", "parking-secret-key-2026")
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(api_key: str = Security(api_key_header)):
    if api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Неверный или отсутствующий API-ключ")
    return api_key


with open("configs/parking_zones.yaml", encoding="utf-8") as f:
    ZONES_CFG = yaml.safe_load(f)["parking_zones"]

detector = ParkingDetector("models/best.onnx")
UPLOAD_DIR = Path("data/processed/uploads")
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)


@app.get("/health", tags=["System"])
def health_check():
    return {"status": "ok", "model": "models/best.onnx"}


@app.get("/api/v1/zones", tags=["Parking"])
def get_parking_zones():
    """Возвращает список всех парковочных зон ТЦ и их вместимость."""
    return ZONES_CFG


@app.post(
    "/api/v1/parking/{zone_id}/predict-frame",
    response_model=FramePredictionResponse,
    tags=["Parking"],
    dependencies=[Depends(verify_api_key)],
)
async def predict_parking_frame(zone_id: str, file: UploadFile = File(...)):
    """Синхронный подсчет свободных мест по одному кадру с камеры (< 200 мс)."""
    if zone_id not in ZONES_CFG:
        raise HTTPException(status_code=404, detail=f"Парковочная зона '{zone_id}' не найдена")

    contents = await file.read()
    np_arr = np.frombuffer(contents, np.uint8)
    img_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if img_bgr is None:
        raise HTTPException(status_code=400, detail="Некорректный формат изображения")

    zone = ZONES_CFG[zone_id]
    max_cap = zone["max_capacity"]

    raw_free, inf_ms = detector.predict_free_spots(img_bgr)
    free_spots = min(raw_free, max_cap)
    occupied = max_cap - free_spots
    occ_percent = round((occupied / max_cap) * 100, 1)

    if free_spots == 0:
        status_text = "Парковка заполнена"
    elif occ_percent >= 85:
        status_text = "Мало свободных мест"
    else:
        status_text = "Есть свободные места"

    return FramePredictionResponse(
        zone_id=zone_id,
        zone_name=zone["name"],
        max_capacity=max_cap,
        free_spots=free_spots,
        occupied_spots=occupied,
        occupancy_percent=occ_percent,
        status=status_text,
        inference_time_ms=round(inf_ms, 2),
    )


@app.post(
    "/api/v1/parking/{zone_id}/analyze-video",
    response_model=VideoTaskResponse,
    tags=["Video Queue"],
    dependencies=[Depends(verify_api_key)],
)
async def analyze_parking_video(zone_id: str, file: UploadFile = File(...)):
    """Асинхронная постановка видеозаписи с камеры в фоновую очередь Celery."""
    if zone_id not in ZONES_CFG:
        raise HTTPException(status_code=404, detail=f"Парковочная зона '{zone_id}' не найдена")

    temp_filename = f"{uuid.uuid4()}_{file.filename}"
    temp_path = UPLOAD_DIR / temp_filename
    with open(temp_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    max_cap = ZONES_CFG[zone_id]["max_capacity"]
    task = analyze_parking_video_task.delay(str(temp_path), zone_id, max_cap)

    return VideoTaskResponse(
        task_id=task.id,
        status="PENDING",
        message="Видео поставлено в очередь на покадровый анализ",
    )


@app.get(
    "/api/v1/tasks/{task_id}",
    response_model=TaskStatusResponse,
    tags=["Video Queue"],
    dependencies=[Depends(verify_api_key)],
)
def get_video_task_status(task_id: str):
    """Проверка статуса и получение результатов анализа видео из очереди Celery."""
    task_result = AsyncResult(task_id, app=celery_app)
    return TaskStatusResponse(
        task_id=task_id,
        status=task_result.status,
        result=task_result.result if task_result.ready() else None,
    )


@app.post(
    "/api/v1/parking/{zone_id}/analyze-batch",
    response_model=VideoTaskResponse,
    tags=["Batch Queue"],
    dependencies=[Depends(verify_api_key)],
)
async def analyze_parking_batch(zone_id: str, files: list[UploadFile] = File(...)):
    """Асинхронная обработка пакета изображений (до 50 кадров) через Celery."""
    if zone_id not in ZONES_CFG:
        raise HTTPException(status_code=404, detail=f"Парковочная зона '{zone_id}' не найдена")

    saved_paths = []
    for file in files:
        safe_name = Path(file.filename).name
        temp_path = UPLOAD_DIR / f"{uuid.uuid4()}_{safe_name}"
        with open(temp_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        saved_paths.append(str(temp_path))

    max_cap = ZONES_CFG[zone_id]["max_capacity"]
    task = analyze_parking_batch_task.delay(saved_paths, zone_id, max_cap)

    return VideoTaskResponse(
        task_id=task.id,
        status="PENDING",
        message=f"Пакет из {len(saved_paths)} изображений поставлен в очередь",
    )
