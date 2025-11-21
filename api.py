from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from model import predict_cost

app = FastAPI(title="Cost Estimator", version="0.1")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    feature_a: float
    feature_b: float
    feature_c: float


def _to_dict(payload: PredictRequest):
    return payload.dict()


@app.get("/")
def read_root():
    return {"status": "ok"}


@app.post("/predict")
def predict(payload: PredictRequest):
    try:
        result = predict_cost(_to_dict(payload))
        return result
    except Exception as exc:  # noqa: BLE001 - just surface message for now
        raise HTTPException(status_code=400, detail=str(exc)) from exc
