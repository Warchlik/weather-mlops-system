import shutil

from fastapi import APIRouter, BackgroundTasks, File, HTTPException, UploadFile

from src.config import RAW_DATA_DIR
from src.domain.schemas import PredictOutput, WeatherInput
from src.services.predictor import ModelPredict
from src.services.trainer import ModelTrainer

api = APIRouter()

train_service = ModelTrainer()
predict_service = ModelPredict()


@api.get("/")
async def root():
    return {"status": "online", "message": "MLOps Weather Service is running"}


@api.post("/predict", response_model=PredictOutput)
async def predict(data: WeatherInput):
    prediction = predict_service.predict(data)

    if prediction is None:
        raise HTTPException(status_code=503, detail="Model nie jest jeszcze wytrenowany")

    return {
        "rain_probability": prediction,
        "is_safe_to_go_out": prediction < 0.3,
        "model_version": "v0.0.1-mock",
    }


@api.post("/train")
async def train(background_tasks: BackgroundTasks, file: UploadFile = File(...)):
    if not file.filename or not file.filename.endswith(".csv"):
        raise HTTPException(status_code=400, detail="System support only .csv files")

    file_location = RAW_DATA_DIR / file.filename
    with open(file_location, "wb+") as file_obj:
        shutil.copyfileobj(file.file, file_obj)

    background_tasks.add_task(train_service.train, str(file_location))

    return {
        "message": "Pliki przyjęte. Trening rozpoczęty w tle.",
        "file_saved_at": str(file_location),
    }
