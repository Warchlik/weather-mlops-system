import os

import joblib
import pandas as pd

from src.config import LATEST_MODEL_PATH
from src.domain.schemas import WeatherInput


class ModelPredict:
    def __init__(self):
        self.model = None
        self.load_model()

    def load_model(self):
        if os.path.exists(LATEST_MODEL_PATH):
            print("Loading model in to memory")
            self.model = joblib.load(LATEST_MODEL_PATH)
        else:
            print("Error witch loading model in to memory")
            self.model = None

    def predict(self, input_data: WeatherInput) -> float | None:
        if not self.model:
            self.load_model()

        if not self.model:
            return None

        data_dict: dict[str, list[float]] = {
            "temperature": [input_data.temperature],
            "pressure": [input_data.pressure],
            "humidity": [input_data.humidity],
            "wind_speed": [input_data.wind_speed],
        }

        df = pd.DataFrame(data_dict)
        prediction = self.model.predict(df)
        return prediction[0]

