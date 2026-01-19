import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor

from src.config import LATEST_MODEL_PATH


class ModelTrainer:
    features: list[str] = []
    target: str | None

    def __init__(self) -> None:
        self.features = ["temperature", "pressure", "humidity", "wind_speed"]
        self.target = "rain_probability"

    def train(self, data_path: str) -> None | dict[str, float | int | str | None]:
        print(f"loading data from {data_path}")

        try:
            df = pd.read_csv(data_path)
        except Exception as e:
            print(f"Error while loading csv file, {e}")
            return None

        missing_cols = [c for c in (self.features + [self.target]) if c not in df.columns]
        if missing_cols:
            print(f"Missing columns {missing_cols}")
            return None

        x = df[self.features]
        y = df[self.target]

        x = x.fillna(0)
        y = y.fillna(0)

        print("Model is trening")
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X=x, y=y)

        score = model.score(X=x, y=y)

        print(f"Score: {score:.4f}")
        joblib.dump(value=model, filename=LATEST_MODEL_PATH)

        return {"status": "success", "score": score, "path": str(LATEST_MODEL_PATH)}
