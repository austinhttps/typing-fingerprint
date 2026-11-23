# Typing Fingerprint — Real-Time Keystroke Biometrics

[![CI Pipeline](https://github.com/austin/typing-fingerprint/actions/workflows/ci.yml/badge.svg)](https://github.com/austin/typing-fingerprint/actions)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![ONNX](https://img.shields.io/badge/ONNX%20Runtime-Accelerated-005ced.svg)](https://onnxruntime.ai/)
[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy)

An end-to-end continuous biometric authentication system recognizing individuals by their physical keystroke dynamics. Watches micro-pauses, hold times, and typing cadences turn into real-time identity verification powered by PyTorch deep metric learning, ONNX Runtime acceleration, and streaming WebSockets.

---

## Key Highlights & Features

- **Deep Metric Learning Architecture:** Hybrid **1D-CNN (TCN) + Bidirectional GRU** projecting timing sequences into a 64-dimensional unit hypersphere trained via **Triplet Margin Loss** with cosine distance.
- **Continuous Real-Time Verification:** Asynchronous WebSocket streaming interface providing sub-15ms inference latency across sliding temporal buffers, with automatic exponential-backoff reconnection.
- **Instant Public Onboarding:** Pre-seeded demo profiles (`demo_natural`, `demo_burst`) and 1-click sample prompt sentences for zero-friction evaluation.
- **Explainability Engine:** Analyzes why typing cadence deviations occur (dwell duration shifts, inter-key pause variance, n-graph divergence).
- **Adversarial Attack Sandbox:** Built-in attack simulation suite testing system defense against automated mechanical bot replays, sluggish hunt-and-peck typists, rapid burst scripts, and stochastic noise.
- **Quantitative Biometric Benchmark Suite:** Implements biometric security evaluation standards: **Equal Error Rate (EER)**, **ROC Curves**, and **AUC** across genuine vs. impostor subject cohorts.
- **Production-Ready Engineering:** Docker multi-stage containerization, 1-click deployment configs (`render.yaml`, `fly.toml`), JSON profile export/import, GitHub Actions CI workflow, and full test suite with Pytest and Ruff.

---

## Biometric Detection Workflow

```
[Typist Input]
       │
       ▼ (performance.now() keydown / keyup events)
[Feature Extractor] ───► Hold Time, Flight Pause, Down-to-Down Latency, Cadence WPM
       │
       ▼ (40-step sliding window)
[1D-CNN + Bi-GRU Neural Model] ───► 64-dimensional L2-normalized embedding
       │
       ▼ (Cosine Similarity Comparison against Enrolled Centroid)
┌───────────────────────────────┬───────────────────────────────┐
│ Similarity >= Dynamic Cutoff  │ Similarity < Dynamic Cutoff   │
│ (Authentic Cadence)           │ (Impostor / Bot Anomaly)      │
├───────────────────────────────┼───────────────────────────────┤
│ Status: Verified Match        │ Status: Mismatch Alert        │
│ Confidence: 70% - 100%        │ Explainability Diagnostic:    │
│ Waveform: Normal motor bounds │ - Dwell / pause deviations    │
└───────────────────────────────┴───────────────────────────────┘
```

---

## Quickstart

### Option A: Local Python Environment
Ensure Python 3.10+ is installed:
```bash
python -m venv .venv
# Windows:
.\.venv\Scripts\pip install -r requirements.txt
# Linux/macOS:
source .venv/bin/activate && pip install -r requirements.txt

# Run server
python main.py
```
Open **`http://127.0.0.1:8000`** in your browser.

### Option B: Docker Container
```bash
docker compose up --build
```
Open **`http://127.0.0.1:8000`**.

---

## Public Cloud Deployment

### Deploy to Render
The repository includes a ready-to-use `render.yaml` specification:
1. Connect your repository in the Render Dashboard.
2. Select **Blueprint** deployment.
3. Render will automatically build the `Dockerfile` and expose the application on port 10000.

### Deploy to Fly.io
```bash
fly launch
fly deploy
```
The included `fly.toml` configures port 8080 routing and automatic machine scaling.

---

## Running Tests & Linting

```bash
# Run Complete Test Suite
pytest -v tests/

# Run Code Quality Linter
ruff check .
```

---

## ONNX Model Export

Export the PyTorch biometric backbone into an optimized ONNX computational graph:
```bash
python src/models/export_onnx.py
```
This produces `models/model.onnx` ready for CPU-accelerated microservice deployment.
