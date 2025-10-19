# ML-based Energy Consumption Forecasting (IoT/Smart Grid)

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red)](https://pytorch.org/)
[![Lightning](https://img.shields.io/badge/Lightning-2.x-purple)](https://lightning.ai/)
[![MLflow](https://img.shields.io/badge/MLflow-Tracking-orange)](https://mlflow.org/)
[![Docker](https://img.shields.io/badge/Docker-Ready-informational)](https://www.docker.com/)

Hierarchical, probabilistic forecasting for household-to-feeder energy demand using multi-resolution temporal models and exogenous weather/holiday signals.

## Overview
- Data ingestion from IoT meters (1–15 min intervals), resampling and quality checks
- Multi-horizon forecasting with N-BEATSx + Temporal Fusion Transformer (TFT)
- Hierarchical reconciliation (bottom-up and MinT) from household -> feeder -> region
- Probabilistic outputs (quantiles, CRPS) and anomaly-aware training (Huber)
- Deployment-ready: batch and streaming forecasts via FastAPI

## Business Context
- Optimize grid load and demand response; reduce peak shaving costs
- Improve procurement and trading with calibrated uncertainty
- KPI targets: sMAPE < 8%, pinball loss p50 < 0.06

## Tech Stack
- Data: Pandas, Polars, PySpark; Weather APIs
- Modeling: PyTorch, PyTorch Forecasting (TFT), GluonTS-compatible metrics
- Orchestration: Prefect, MLflow, DVC
- Serving: FastAPI, Uvicorn, Docker

## Repository Structure
```
energy-forecast/
  data/
  notebooks/
  src/
    data/
      load.py
      preprocess.py
      calendar.py
    models/
      tft.py
      nbeatsx.py
      reconcile.py
    train.py
    evaluate.py
    forecast.py
  configs/
    tft.yaml
    nbeatsx.yaml
  serving/
    api.py
  tests/
  docker/
    Dockerfile
```

## Sample Results (synthetic)
- Household: sMAPE 7.6%, MASE 0.81
- Feeder: sMAPE 5.2%, MASE 0.64
- Calibration: Avg coverage (P10–P90): 79.8% (target 80%)

## Installation
```
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## Usage
Train TFT:
```
python -m src.train --config configs/tft.yaml
```
Evaluate and plot:
```
python -m src.evaluate --horizon 168
```
Serve forecasts:
```
uvicorn serving.api:app --host 0.0.0.0 --port 8080
```

## Roadmap
- Probabilistic reconciliation (ERM, conformal prediction)
- Exogenous data: satellite irradiance, tariffs
- On-device edge model for sub-1s inference
