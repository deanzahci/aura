"""FastAPI service exposing the p300_v1 prediction endpoint.

POST /predict/p300_v1
- body: {
    "features": [[...], ...]    # optional: list of feature vectors (n_samples x n_features)
    "epochs": [[[...], ...], ...] # optional: list of epochs (n_epochs x channels x timepoints)
}

If both provided, `features` is used. The service loads the model from
`models/p300_v1/cache/default`.
"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import List, Optional
import os
import numpy as np

from models.p300_v1.deploy import P300Deployer


class PredictRequest(BaseModel):
    features: Optional[List[List[float]]] = None
    # epochs: list of epochs, each epoch is list of lists (channels x timepoints)
    epochs: Optional[List[List[List[float]]]] = None


app = FastAPI()

# default cache dir relative to repo
DEFAULT_CACHE = os.path.join(os.path.dirname(__file__), '..', 'models', 'p300_v1', 'cache', 'default')
DEFAULT_CACHE = os.path.normpath(DEFAULT_CACHE)


@app.post('/predict/p300_v1')
def predict(req: PredictRequest):
    deployer = P300Deployer(DEFAULT_CACHE)
    if req.features:
        X = np.array(req.features, dtype=float)
        try:
            y = deployer.predict_from_features(X)
            return {'predictions': y.tolist()}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    if req.epochs:
        try:
            # convert list -> numpy arrays per epoch
            epochs = [np.array(ep, dtype=float) for ep in req.epochs]
            y = deployer.predict_epochs(epochs)
            return {'predictions': y.tolist()}
        except Exception as e:
            raise HTTPException(status_code=400, detail=str(e))
    raise HTTPException(status_code=400, detail='Either features or epochs must be provided')


if __name__ == '__main__':
    import uvicorn
    uvicorn.run(app, host='127.0.0.1', port=8001)
