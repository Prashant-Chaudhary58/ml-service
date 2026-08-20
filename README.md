# ML Service — Scholarship Recommendation

A Python FastAPI microservice that provides ML-powered match scoring for the scholarship recommendation system.

## Setup

```bash
# 1. Create & activate a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

# 2. Install dependencies
pip install -r requirements.txt

# 3. Train the model (generates model.pkl)
python train.py

# 4. Start the API server
uvicorn main:app --reload --port 8000
```

## Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/health` | Health check — confirms model is loaded |
| `POST` | `/predict` | Predict match scores for a student-scholarship list |
| `GET` | `/docs` | Interactive Swagger UI (auto-generated) |

## Architecture

```
Node.js Backend
    │
    ├── Rule-based filter (IELTS, deadline, country) ← stays in Node.js
    │
    └── POST http://localhost:8000/predict
            │
            └── Python FastAPI (Random Forest model)
                    └── Returns: [{ id, match_score, reasons, feature_importances }]
```

## Fallback Behaviour
If the ML service is unreachable, the Node.js backend automatically falls back to the existing rule-based scoring algorithm. The app will always work.

## Environment Variables
Add to `backend/.env`:
```
ML_SERVICE_URL=http://localhost:8000
```
