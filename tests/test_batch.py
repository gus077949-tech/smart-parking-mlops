import glob
import time
import requests

API_URL = "http://localhost:8000"
ZONE_ID = "north_entrance"

def run_batch_test():
    image_paths = glob.glob("data/raw/train/images/*.jpg")[:50]
    print(f"1. Prepared images: {len(image_paths)}")

    files = [("files", (p, open(p, "rb"), "image/jpeg")) for p in image_paths]
    
    print("2. Sending batch to FastAPI...")
    resp = requests.post(f"{API_URL}/api/v1/parking/{ZONE_ID}/analyze-batch", files=files)
    resp.raise_for_status()
    
    data = resp.json()
    task_id = data["task_id"]
    print(f"   Task created! ID: {task_id} | Status: {data['status']}")
    print("3. Waiting for Celery worker...")
    while True:
        status_resp = requests.get(f"{API_URL}/api/v1/tasks/{task_id}").json()
        status = status_resp["status"]
        if status == "SUCCESS":
            res = status_resp["result"]
            print("\nBATCH PROCESSING RESULT")
            print(f"Parking zone:     {res['zone_id']}")
            print(f"Processed frames: {res['processed_images']} pcs")
            print(f"Avg free spots:   {res['average_free_spots']}")
            print(f"Sample 1st frame: {res['items'][0]}")
            break
        elif status == "FAILURE":
            print("Ошибка обработки задачи:", status_resp)
            break
        time.sleep(0.5)

if __name__ == "__main__":
    run_batch_test()
