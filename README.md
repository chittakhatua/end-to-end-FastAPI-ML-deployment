# FastAPI + ML Model Deployment (End-to-end)

## Overview
This project trains a simple ML model (RandomForest on Iris) and deploys it using FastAPI.
Includes:
- `train.py` : trains and saves the model to `models/model.joblib`
- `app.py` : FastAPI app that loads the model and serves prediction endpoints
- `requirements.txt` : Python dependencies
- `Dockerfile` : Build container image
- `test_request.json` : Example JSON payload for predictions

## Quickstart (local)

1. Create a virtual environment and install requirements:
```bash
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

2. Train the model:
```bash
python train.py
```

3. Run the API:
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

4. Predict (example):
```bash
curl -X POST "http://127.0.0.1:8000/predict" -H "Content-Type: application/json" -d @test_request.json
```

## Docker
Build:
```bash
docker build -t fastapi-ml-demo .
```
Run:
```bash
docker run -p 8000:8000 fastapi-ml-demo
```

## Endpoints
- `GET /health` : returns {"status":"ok"}
- `POST /predict` : returns model prediction and probability
- `POST /predict/batch` : accepts list of samples and returns predictions

