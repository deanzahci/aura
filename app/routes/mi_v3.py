from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import numpy as np
import os

from models.mi_v3.deploy import Deployer

router = APIRouter()

class PredictRequest(BaseModel):
    features: Optional[List[List[float]]] = None
    epochs: Optional[List[List[List[float]]]] = None


@router.post('/predict')
def predict(req: PredictRequest):
    cache = os.path.join(os.path.dirname(__file__), '..', 'models', 'mi_v3', 'cache', 'demo_fbcsp')
    cache = os.path.normpath(cache)
    try:
        d = Deployer(cache)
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
            y = d.predict_epochs(epochs, fs=125)
            return {'predictions': y.tolist()}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))

    raise HTTPException(status_code=400, detail='Either features or epochs must be provided')
