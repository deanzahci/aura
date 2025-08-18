from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import os

# Minimal wrapper that will be replaced later with your app logic
from models.p300_v1.deploy import P300Deployer

router = APIRouter()

class PredictRequest(BaseModel):
    features: Optional[List[List[float]]] = None
    epochs: Optional[List[List[List[float]]]] = None


@router.post('/predict')
def predict(req: PredictRequest):
    cache = os.path.join(os.path.dirname(__file__), '..', 'models', 'p300_v1', 'cache', 'default')
    cache = os.path.normpath(cache)
    try:
        d = P300Deployer(cache)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f'Failed to load deployer: {e}')

    if req.features:
        X = np.array(req.features, dtype=float)
        try:
            y = d.predict_from_features(X)
            return {'predictions': y.tolist()}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    if req.epochs:
        try:
            epochs = [np.array(ep, dtype=float) for ep in req.epochs]
            y = d.predict_epochs(epochs)
            return {'predictions': y.tolist()}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    raise HTTPException(status_code=400, detail='Either features or epochs must be provided')
