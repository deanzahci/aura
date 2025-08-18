"""Minimal FastAPI app for mi_v3 predictions.

Exposes POST /predict_run which accepts JSON body with `data_root` and `runs`.
This keeps file I/O simple for your app wiring; if you prefer file upload endpoints
I can add them similarly to the p300 app.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List

from .api_adapter import predict_from_run

app = FastAPI(title="AURA MI v3 API")


class PredictRequest(BaseModel):
    data_root: str
    runs: List[int]


@app.post('/predict_run')
async def predict_run(req: PredictRequest):
    try:
        preds = predict_from_run(req.data_root, req.runs)
        return {'predictions': preds}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
