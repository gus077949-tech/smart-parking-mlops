import time
from pathlib import Path
import cv2
import numpy as np
import onnxruntime as ort

class ParkingDetector:
    def __init__(self, model_path: str = "models/best.onnx", conf_thresh: float = 0.35, iou_thresh: float = 0.45):
        if not Path(model_path).exists():
            raise FileNotFoundError(f"Модель не найдена: {model_path}")
        self.session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.conf_thresh = conf_thresh
        self.iou_thresh = iou_thresh
        self.target_class_id = 1

        # Прогрев сессии ONNX при старте сервера, чтобы 1-й запрос не тормозил
        dummy = np.zeros((1, 3, 640, 640), dtype=np.float32)
        for _ in range(3):
            self.session.run(None, {self.input_name: dummy})


    def predict_free_spots(self, image_bgr: np.ndarray) -> tuple[int, float]:
        """Возвращает (количество свободных мест, время инференса в мс)."""
        start = time.perf_counter()

        # Препроцессинг: BGR -> RGB, ресайз 640x640, нормализация, формат (1, 3, 640, 640)
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_resized = cv2.resize(img_rgb, (640, 640))
        blob = img_resized.astype(np.float32) / 255.0
        blob = np.transpose(blob, (2, 0, 1))[np.newaxis, ...]

        # Инференс ONNX
        outputs = self.session.run(None, {self.input_name: blob})[0]
        # Выход YOLOv8 имеет форму (1, 6, 8400) -> транспонируем в (8400, 6): [cx, cy, w, h, score_cls0, score_cls1]
        preds = np.squeeze(outputs).T

        scores = preds[:, 4 + self.target_class_id]
        mask = scores > self.conf_thresh
        filtered_preds = preds[mask]
        filtered_scores = scores[mask]

        if len(filtered_preds) == 0:
            return 0, (time.perf_counter() - start) * 1000

        # Перевод [cx, cy, w, h] в [x, y, w, h] для NMS
        boxes = []
        for cx, cy, w, h in filtered_preds[:, :4]:
            boxes.append([int(cx - w / 2), int(cy - h / 2), int(w), int(h)])

        indices = cv2.dnn.NMSBoxes(boxes, filtered_scores.tolist(), self.conf_thresh, self.iou_thresh)
        free_spots = len(indices) if len(indices) > 0 else 0

        elapsed_ms = (time.perf_counter() - start) * 1000
        return free_spots, elapsed_ms
