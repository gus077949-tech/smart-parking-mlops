import shutil
from pathlib import Path

import mlflow
from ultralytics import YOLO, settings


def on_epoch_end(trainer):
    """Выводит сводку метрик сразу после завершения каждой эпохи."""
    epoch = trainer.epoch + 1
    epochs = trainer.epochs
    metrics = trainer.metrics
    map50 = metrics.get("metrics/mAP50(B)", 0.0)
    map50_95 = metrics.get("metrics/mAP50-95(B)", 0.0)
    print(
        f"\n>>> [Эпоха {epoch}/{epochs} завершена] "
        f"mAP50: {map50:.4f} | mAP50-95: {map50_95:.4f}\n",
        flush=True
    )

def train_model():
    # Включаем встроенную интеграцию Ultralytics с MLflow
    settings.update({"mlflow": True})
    
    # Настраиваем локальный трекинг MLflow
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    mlflow.set_experiment("smart-parking-yolov8")

    train_params = {
        "data": "data/raw/data.yaml",
        "epochs": 15,
        "imgsz": 640,
        "batch": 16,
        "project": "runs/detect",
        "name": "parking_yolov8n",
        "exist_ok": True,
        "verbose": True,  # Принудительный подробный вывод батчей и эпох
        "workers": 0      # На Windows избегает подвисаний многопоточности DataLoader
    }

    print("Загрузка базовой модели YOLOv8n...", flush=True)
    model = YOLO("yolov8n.pt")

    # Регистрируем наш обработчик конца эпохи
    model.add_callback("on_fit_epoch_end", on_epoch_end)

    print("Старт обучения...", flush=True)
    model.train(**train_params)

    best_weights_src = Path("runs/detect/parking_yolov8n/weights/best.pt")
    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)
    best_weights_dst = models_dir / "best.pt"

    if best_weights_src.exists():
        shutil.copy(best_weights_src, best_weights_dst)
        print(f"Лучшие веса сохранены в {best_weights_dst}", flush=True)
    else:
        raise FileNotFoundError("Не найден файл весов best.pt после обучения!")

if __name__ == "__main__":
    train_model()
