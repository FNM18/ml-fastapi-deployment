from pydantic import BaseModel

class PredictionRequest(BaseModel):
    temperature: float
    pressure: float
    vibration: float
    humidity: float
