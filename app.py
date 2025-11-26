
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import numpy as np
import os
from typing import List

MODEL_PATH = os.path.join("models", "model.joblib")

app = FastAPI(title="FastAPI ML Deployment Demo")

class Sample(BaseModel):
    features: List[float]

class BatchSamples(BaseModel):
    samples: List[List[float]]

def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(f"Model file not found at {MODEL_PATH}. Please run `python train.py`.")
    data = joblib.load(MODEL_PATH)
    return data

MODEL_DATA = None

@app.on_event("startup")
def startup_event():
    global MODEL_DATA
    MODEL_DATA = load_model()

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(sample: Sample):
    model = MODEL_DATA["model"]
    target_names = MODEL_DATA.get("target_names", None)
    x = np.array(sample.features).reshape(1, -1)
    try:
        pred = model.predict(x)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(x).tolist()
        label = int(pred[0])
        label_name = target_names[label] if target_names is not None else str(label)
        return {"prediction": label, "label": label_name, "probability": proba}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/predict/batch")
def predict_batch(batch: BatchSamples):
    model = MODEL_DATA["model"]
    target_names = MODEL_DATA.get("target_names", None)
    X = np.array(batch.samples)
    try:
        preds = model.predict(X)
        proba = None
        if hasattr(model, "predict_proba"):
            proba = model.predict_proba(X).tolist()
        results = []
        for i, p in enumerate(preds):
            label = int(p)
            label_name = target_names[label] if target_names is not None else str(label)
            item = {"index": i, "prediction": int(p), "label": label_name}
            results.append(item)
        return {"results": results, "probability": proba}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))
