import shutil

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from src.config import RAW_DATA_DIR
from src.domain.schemas import PredictOutput, WeatherInput

api = APIRouter()


@api.get("/")
async def root():
    return {"status": "online", "message": "MLOps Weather Service is running"}


@api.post("/predict", response_model=PredictOutput)
async def predict(data: WeatherInput):
    # Todo -> dodać tutaj odpytanie modelu o dane
    mock_prob = (data.humidity * 0.5 + data.pressure * 0.01) / 100

    return {
        "rain_probability": mock_prob,
        "is_safe_to_go_out": mock_prob < 0.3,
        "model_version": "v0.0.1-mock",
    }


@api.post("/train")
async def train(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="System support only .csv files")

    file_location = RAW_DATA_DIR / file.filename
    with open(file_location, "wb+") as file_obj:
        shutil.copyfileobj(file.file, file_obj)

    # background_tasks.add_task(train_model, str(file_location))

    return {
        "message": "Pliki przyjęte. Trening rozpoczęty w tle.",
        "file_saved_at": str(file_location),
    }
