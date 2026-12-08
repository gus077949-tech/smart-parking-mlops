import os
import shutil
import zipfile
from pathlib import Path
import requests
import yaml
from dotenv import load_dotenv

def download_dataset():
    load_dotenv()
    
    api_key = os.getenv("ROBOFLOW_API_KEY")
    workspace = os.getenv("ROBOFLOW_WORKSPACE")
    project = os.getenv("ROBOFLOW_PROJECT")
    version = os.getenv("ROBOFLOW_VERSION", "1")

    if not all([api_key, workspace, project]):
        raise ValueError("Не заданы переменные окружения ROBOFLOW_* в файле .env")

    target_dir = Path("data/raw").resolve()
    target_dir.mkdir(parents=True, exist_ok=True)

    # Получаем прямую ссылку на ZIP-архив в формате yolov8 через официальный API Roboflow
    base_url = "https://api." + "roboflow.com"
    meta_url = f"{base_url}/{workspace}/{project}/{version}/yolov8?api_key={api_key}"
    print(f"Запрос метаданных датасета: {workspace}/{project} (v{version})...")
    resp = requests.get(meta_url, timeout=30)
    resp.raise_for_status()
    
    zip_link = resp.json()["export"]["link"]
    zip_path = target_dir / "dataset.zip"

    print("Скачивание архива с Roboflow...")
    with requests.get(zip_link, stream=True, timeout=60) as r:
        r.raise_for_status()
        with open(zip_path, "wb") as f:
            for chunk in r.iter_content(chunk_size=8192):
                f.write(chunk)

    print("Распаковка архива...")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(target_dir)
    zip_path.unlink()  # Удаляем временный архив

    # Ищем data.yaml и поправляем пути
    found_yamls = list(target_dir.rglob("data.yaml"))
    if not found_yamls:
        raise FileNotFoundError("Файл data.yaml не найден после распаковки!")

    data_yaml_path = found_yamls[0]
    if data_yaml_path.parent != target_dir:
        sub_dir = data_yaml_path.parent
        for item in sub_dir.iterdir():
            dest = target_dir / item.name
            if dest.exists():
                shutil.rmtree(dest) if dest.is_dir() else dest.unlink()
            shutil.move(str(item), str(dest))
        sub_dir.rmdir()
        data_yaml_path = target_dir / "data.yaml"

    with open(data_yaml_path, "r", encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)

    data_cfg["path"] = str(target_dir)
    data_cfg["train"] = "train/images"
    data_cfg["val"] = "valid/images"
    if (target_dir / "test/images").exists():
        data_cfg["test"] = "test/images"

    with open(data_yaml_path, "w", encoding="utf-8") as f:
        yaml.dump(data_cfg, f, sort_keys=False)

    print(f"Датасет успешно скачан и настроен! Классы: {data_cfg.get('names')}")

if __name__ == "__main__":
    download_dataset()
