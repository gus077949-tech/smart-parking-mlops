import glob
import time
import requests

API_URL = "http://localhost:8000"
ZONE_ID = "north_entrance"

def run_batch_test():
    image_paths = glob.glob("data/raw/train/images/*.jpg")[:50]
    print(f"1. Подготовлено изображений: {len(image_paths)}")

    files = [("files", (p, open(p, "rb"), "image/jpeg")) for p in image_paths]
    
    print("2. Отправка пакета в FastAPI...")
    resp = requests.post(f"{API_URL}/api/v1/parking/{ZONE_ID}/analyze-batch", files=files)
    resp.raise_for_status()
    
    data = resp.json()
    task_id = data["task_id"]
    print(f"   Задача создана! ID: {task_id} | Статус: {data['status']}")

    print("3. Ожидание обработки воркером Celery...")
    while True:
        status_resp = requests.get(f"{API_URL}/api/v1/tasks/{task_id}").json()
        status = status_resp["status"]
        if status == "SUCCESS":
            res = status_resp["result"]
            print("\n=== РЕЗУЛЬТАТ ОБРАБОТКИ ПАКЕТА ===")
            print(f"Зона парковки:        {res['zone_id']}")
            print(f"Обработано кадров:    {res['processed_images']} шт.")
            print(f"Среднее своб. мест:   {res['average_free_spots']}")
            print(f"Пример 1-го кадра:    {res['items'][0]}")
            break
        elif status == "FAILURE":
            print("Ошибка обработки задачи:", status_resp)
            break
        time.sleep(0.5)

if __name__ == "__main__":
    run_batch_test()
