import json
import time
from datetime import datetime, timezone
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort
from prometheus_client import Counter, Gauge, Histogram

# 8 метрик для 8 панелей Grafana
REQUESTS_TOTAL = Counter("parking_requests_total", "Total processed parking frames")
ERRORS_TOTAL = Counter("parking_errors_total", "Total inference errors")
INFERENCE_LATENCY = Histogram("parking_inference_ms", "Model inference latency in ms", buckets=[10, 25, 50, 100, 200, 500])
FREE_SPOTS_GAUGE = Gauge("parking_free_spots_current", "Current detected free parking spots")
AVG_CONF_GAUGE = Gauge("parking_avg_confidence", "Average detection confidence")
BRIGHTNESS_GAUGE = Gauge("parking_frame_brightness", "Frame mean brightness (0-255)")
CONTRAST_GAUGE = Gauge("parking_frame_contrast", "Frame contrast (std)")
SHARPNESS_GAUGE = Gauge("parking_frame_sharpness", "Frame sharpness (Laplacian variance)")

class ParkingDetector:
    def __init__(self, model_path: str = "models/best.onnx", conf_thresh: float = 0.35, iou_thresh: float = 0.45):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.target_class_id = 1

        self.log_path = Path("logs/predictions.jsonl")
        self.log_path.parent.mkdir(exist_ok=True)

        dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
        for _ in range(3):
            self.session.run(None, {self.input_name: dummy})

    def _record_metrics(self, image_bgr: np.ndarray, free_spots: int, avg_conf: float, elapsed_ms: float) -> None:
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
        sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())

        # Обновляем Prometheus
        REQUESTS_TOTAL.inc()
        INFERENCE_LATENCY.observe(elapsed_ms)
        FREE_SPOTS_GAUGE.set(free_spots)
        AVG_CONF_GAUGE.set(avg_conf)
        BRIGHTNESS_GAUGE.set(brightness)
        CONTRAST_GAUGE.set(contrast)
        SHARPNESS_GAUGE.set(sharpness)

        # Пишем в JSONL лог
        record = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "free_spots": free_spots,
            "avg_confidence": round(avg_conf, 3),
            "inference_ms": round(elapsed_ms, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "sharpness": round(sharpness, 2),
        }
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

    def predict_free_spots(self, image_bgr: np.ndarray) -> tuple[int, float]:
        start = time.perf_counter()
        try:
            img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
            img_resized = cv2.resize(img_rgb, (640, 640))
            blob = img_resized.astype(np.float32) / 255.0
            blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

            outputs = self.session.run(None, {self.input_name: blob})[0]
            preds = np.squeeze(outputs).T

            scores = preds[:, 4 + self.target_class_id]
            mask = scores > self.conf_thresh
            filtered_preds = preds[mask]
            filtered_scores = scores[mask]

            if len(filtered_preds) == 0:
                elapsed_ms = (time.perf_counter() - start) * 1000
                self._record_metrics(image_bgr, 0, 0.0, elapsed_ms)
                return 0, elapsed_ms

            boxes = [[int(cx - w / 2), int(cy - h / 2), int(w), int(h)] for cx, cy, w, h in filtered_preds[:, :4]]
            indices = cv2.dnn.NMSBoxes(boxes, filtered_scores.tolist(), self.conf_thresh, self.iou_thresh)
            free_spots = len(indices) if len(indices) > 0 else 0
            avg_conf = float(np.mean(filtered_scores[indices.flatten()])) if free_spots > 0 else 0.0

            elapsed_ms = (time.perf_counter() - start) * 1000
            self._record_metrics(image_bgr, free_spots, avg_conf, elapsed_ms)
            return free_spots, elapsed_ms
        except Exception:
            ERRORS_TOTAL.inc()
            raise
