from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import joblib
import numpy as np
import os

app = FastAPI()

# ----- cargar modelo -----

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
model_path = os.path.join(BASE_DIR, "..", "saved_model", "model.pkl")

model = joblib.load(model_path)

# ----- esquema de datos -----

class PredictionRequest(BaseModel):
    features: List[float]

# ----- endpoints -----

@app.get("/")
def read_root():
    return {"message": "ML API is running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    
    data = np.array(request.features).reshape(1, -1)

    prediction = model.predict(data)

    result = int(prediction[0])

    if result == 0:
        diagnosis = "malignant"
    else:
        diagnosis = "benign"

    return {"prediction": diagnosis}