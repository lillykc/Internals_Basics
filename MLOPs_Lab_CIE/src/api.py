from fastapi import FastAPI
from pydantic import BaseModel, Field
import joblib
import datetime
import json
import os

app = FastAPI()

# Load model
model = joblib.load("models/best_model.pkl")

# Create logs folder if not exists
os.makedirs("logs", exist_ok=True)

# Input validation
class InputData(BaseModel):
    release_angle: float = Field(..., ge=10, le=45)
    spin_rate_rpm: int = Field(..., ge=500, le=3000)
    air_density: float = Field(..., ge=1.0, le=1.3)
    pitch_type_index: int = Field(..., ge=1, le=4)

@app.get("/health")
def health():
    return {"alive": True, "service": "UltraTrack ball_speed_kmph API"}

@app.post("/score")
def score(data: InputData):
    input_dict = data.dict()
    values = list(input_dict.values())

    prediction = model.predict([values])[0]

    # Log prediction
    log_entry = {
        "timestamp": str(datetime.datetime.now()),
        "input": input_dict,
        "prediction": float(prediction)
    }

    with open("logs/predictions.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    return {"prediction": float(prediction)}