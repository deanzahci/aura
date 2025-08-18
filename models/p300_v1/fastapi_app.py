"""Minimal FastAPI app to expose the P300 predict endpoint.

This app accepts two uploaded files:
- `eeg_file`: the raw EEG file (tab-separated as expected by `P300Classifier.load_data`)
- `events_file`: the stim/events CSV with `timestamp` and `event` columns

It writes them to a temp dir, calls the adapter, and returns predictions as JSON.

Start with:
    uvicorn models.p300_v1.fastapi_app:app --reload

Note: this file is intentionally small — dependency (fastapi, uvicorn) must be installed in your env.
"""

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
import tempfile
import os

from .api_adapter import predict_from_files

app = FastAPI(title="AURA P300 API")


@app.post("/predict")
async def predict(eeg_file: UploadFile = File(...), events_file: UploadFile = File(...)):
    # Persist uploaded files to a temporary directory
    try:
        with tempfile.TemporaryDirectory() as td:
            eeg_path = os.path.join(td, 'eeg.tsv')
            events_path = os.path.join(td, 'events.csv')

            # write EEG
            with open(eeg_path, 'wb') as f:
                f.write(await eeg_file.read())

            # write events
            with open(events_path, 'wb') as f:
                f.write(await events_file.read())

            preds = predict_from_files(eeg_path, events_path)

        return JSONResponse({'predictions': preds})
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
