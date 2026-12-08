from pydantic import BaseModel, Field


class FramePredictionResponse(BaseModel):
    zone_id: str = Field(..., example="north_entrance")
    zone_name: str = Field(..., example="Северный вход (у кинотеатра)")
    max_capacity: int = Field(..., example=150)
    free_spots: int = Field(..., example=42)
    occupied_spots: int = Field(..., example=108)
    occupancy_percent: float = Field(..., example=72.0)
    status: str = Field(..., example="Есть свободные места")
    inference_time_ms: float = Field(..., example=21.4)

class VideoTaskResponse(BaseModel):
    task_id: str
    status: str
    message: str

class TaskStatusResponse(BaseModel):
    task_id: str
    status: str
    result: dict | None = None
