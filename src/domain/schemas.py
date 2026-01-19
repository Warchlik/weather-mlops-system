from pydantic import BaseModel, Field


class WeatherInput(BaseModel):
    temperature: float = Field(..., description="Temperature in Celsjus")
    pressure: float = Field(..., description="Pressure in hPa")
    humidity: float = Field(..., description="Humidity of air in %")
    wind_speed: float = Field(..., description="Speed of wind in km/h")

    class Config:
        json_schema_extra = {
            "example": {
                "temperature": 25.2,
                "pressure": 1018.4,
                "humidity": 44.9,
                "wind_speed": 9.8,
            }
        }


class PredictOutput(BaseModel):
    rain_propability: float = Field(..., description="Rain propability (0-1)")
    is_safe_to_go_out: bool
    model_version: str
