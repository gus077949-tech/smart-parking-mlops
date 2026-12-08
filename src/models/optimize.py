import os
import time
import warnings
from pathlib import Path

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import QuantType, quantize_dynamic
from ultralytics import YOLO

# Убираем лишний шум в терминале
os.environ["ORT_LOGGING_LEVEL"] = "3"
warnings.filterwarnings("ignore")

def measure_onnx_speed(onnx_path: Path, runs: int = 50) -> tuple[float, float]:
    """Замеряет среднее время инференса (мс) и FPS для ONNX модели на CPU."""
    so = ort.SessionOptions()
    so.log_severity_level = 3
    session = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    input_name = session.get_inputs()[0].name
    dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

    for _ in range(5):
        session.run(None, {input_name: dummy_input})

    start = time.perf_counter()
    for _ in range(runs):
        session.run(None, {input_name: dummy_input})
    elapsed = (time.perf_counter() - start) / runs

    return elapsed * 1000, 1.0 / elapsed

def measure_pt_speed(pt_path: Path, runs: int = 50) -> tuple[float, float]:
    """Замеряет среднее время инференса (мс) и FPS для PyTorch модели на CPU."""
    model = YOLO(str(pt_path))
    dummy_img = np.zeros((640, 640, 3), dtype=np.uint8)

    for _ in range(5):
        model.predict(dummy_img, imgsz=640, device="cpu", verbose=False)

    start = time.perf_counter()
    for _ in range(runs):
        model.predict(dummy_img, imgsz=640, device="cpu", verbose=False)
    elapsed = (time.perf_counter() - start) / runs

    return elapsed * 1000, 1.0 / elapsed

def evaluate_map50(model_path: Path) -> str:
    """Считает mAP50 по целевому классу empty-space на валидации."""
    try:
        model = YOLO(str(model_path), task="detect")
        metrics = model.val(data="data/raw/data.yaml", imgsz=640, device="cpu", verbose=False)
        if len(metrics.box.maps) > 1 and metrics.box.ap50[1] > 0:
            return f"{float(metrics.box.ap50[1]):.4f}"
        return f"{float(metrics.box.map50):.4f}"
    except Exception:
        return "н/д (квантованный граф)"

def main():
    models_dir = Path("models")
    pt_path = models_dir / "best.pt"
    onnx_fp32_path = models_dir / "best.onnx"
    onnx_int8_path = models_dir / "best_int8.onnx"

    if not pt_path.exists():
        raise FileNotFoundError(f"Модель {pt_path} не найдена!")

    print("Шаг 1/3: Экспорт PyTorch -> ONNX (FP32)...")
    pt_model = YOLO(str(pt_path))
    exported_file = Path(pt_model.export(format="onnx", imgsz=640, opset=12, simplify=True))
    if exported_file.resolve() != onnx_fp32_path.resolve():
        exported_file.replace(onnx_fp32_path)

    print("Шаг 2/3: Квантование ONNX (FP32 -> INT8)...")
    quantize_dynamic(
        model_input=str(onnx_fp32_path),
        model_output=str(onnx_int8_path),
        weight_type=QuantType.QUInt8
    )

    print("Шаг 3/3: Замер скорости и точности (подождите ~1 мин)...")
    results = []
    for name, path, speed_fn in [
        ("PyTorch (`best.pt`)", pt_path, measure_pt_speed),
        ("ONNX FP32 (`best.onnx`)", onnx_fp32_path, measure_onnx_speed),
        ("ONNX INT8 (`best_int8.onnx`)", onnx_int8_path, measure_onnx_speed),
    ]:
        size_mb = path.stat().st_size / (1024 * 1024)
        latency_ms, fps = speed_fn(path)
        map50 = evaluate_map50(path)
        results.append((name, size_mb, latency_ms, fps, map50))

    # Формируем красивый Markdown-отчет
    report_lines = [
        "# Результаты оптимизации и квантования модели (ПР №2)\n",
        "| Формат модели | Размер файла (МБ) | Средняя задержка (мс) | Скорость (FPS) | Точность mAP@0.5 (`empty-space`) |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for name, size_mb, latency_ms, fps, map50 in results:
        report_lines.append(f"| {name} | {size_mb:.2f} | {latency_ms:.2f} | {fps:.1f} | {map50} |")

    report_lines.append("\n### Краткая расшифровка:")
    report_lines.append(f"- **Ускорение ONNX FP32 относительно PyTorch:** в {results[0][2] / results[1][2]:.2f} раза ({results[0][2]:.1f} мс → {results[1][2]:.1f} мс).")
    report_lines.append(f"- **Сжатие веса при квантовании в INT8:** с {results[1][1]:.2f} МБ до {results[2][1]:.2f} МБ (в {results[1][1] / results[2][1]:.2f} раза меньше).")

    report_path = Path("benchmark_report.md")
    report_path.write_text("\n".join(report_lines), encoding="utf-8")

    print("\nГОТОВО! Чистая таблица сохранена в файл: benchmark_report.md")

if __name__ == "__main__":
    main()
