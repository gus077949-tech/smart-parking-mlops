import glob
from pathlib import Path

import cv2
import pandas as pd
from evidently.legacy.metric_preset import DataDriftPreset
from evidently.legacy.report import Report

from src.api.detector import ParkingDetector


def collect_metrics(detector: ParkingDetector, image_paths: list[str], weather_drift: bool = False) -> pd.DataFrame:
    """Прогоняет кадры через детектор и собирает таблицу признаков + предсказаний."""
    log_file = Path("logs/predictions.jsonl")
    log_file.unlink(missing_ok=True)  # Очищаем лог перед замером партии

    for idx, p in enumerate(image_paths):
        img = cv2.imread(p)
        if img is None:
            continue
        if weather_drift and idx % 2 == 0:
            # Имитация ухудшения погоды: сумерки/дождь и снижение резкости камеры
            img = cv2.convertScaleAbs(img, alpha=0.65, beta=-35)
            img = cv2.GaussianBlur(img, (5, 5), 0)
        detector.predict_free_spots(img)

    return pd.read_json(log_file, lines=True).drop(columns=["timestamp"])

def main():
    detector = ParkingDetector("models/best.onnx")
    train_imgs = glob.glob("data/raw/train/images/*.jpg")[:80]
    valid_imgs = glob.glob("data/raw/valid/images/*.jpg")

    print("1. Сбор логов для эталонной выборки (Reference)...")
    ref_df = collect_metrics(detector, train_imgs, weather_drift=False)

    print("2. Сбор логов для продакшн-потока с изменением погоды (Current)...")
    cur_df = collect_metrics(detector, valid_imgs, weather_drift=True)

    print("3. Расчет Data Drift в Evidently AI...")
    report = Report(metrics=[DataDriftPreset()])
    report.run(reference_data=ref_df, current_data=cur_df)

    out_path = Path("monitoring_drift_report.html")
    report.save_html(str(out_path))
    print(f"DONE! Report saved to {out_path}")

if __name__ == "__main__":
    main()
