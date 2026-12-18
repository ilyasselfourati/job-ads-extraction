#!/usr/bin/env sh
set -eu

mlflow server \
    --backend-store-uri sqlite:////app/data/mlflow.db \
    --default-artifact-root /app/data/mlartifacts \
    --host 0.0.0.0 \
    --port 5000 &

python -c "
import os
import time

import requests

for _ in range(30):
    try:
        requests.get('http://127.0.0.1:5000/health', timeout=1).raise_for_status()
        break
    except requests.RequestException:
        time.sleep(1)
else:
    raise SystemExit('Le serveur MLflow ne repond pas.')

requests.post(
    'http://127.0.0.1:5000/api/2.0/mlflow/experiments/create',
    json={'name': os.getenv('JOBSCOPE_MLFLOW_EXPERIMENT', 'jobscope')},
    timeout=5,
)
"

exec uvicorn jobscope.api.main:app --host 0.0.0.0 --port 8000
