This folder contains small FastAPI services for models.

p300_fastapi.py
- POST /predict/p300_v1
  - body: { features: [[...]], epochs: [[[...]]]} 
  - hits models/p300_v1/deploy.P300Deployer using cache at models/p300_v1/cache/default

Run locally:

python services/p300_fastapi.py

or

uvicorn services.p300_fastapi:app --reload --port 8001
