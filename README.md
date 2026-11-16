# Typing Fingerprint — Real-Time Keystroke Biometrics

[![CI Pipeline](https://github.com/austin/typing-fingerprint/actions/workflows/ci.yml/badge.svg)](https://github.com/austin/typing-fingerprint/actions)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2+-ee4c2c.svg)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110+-009688.svg)](https://fastapi.tiangolo.com)
[![ONNX](https://img.shields.io/badge/ONNX%20Runtime-Accelerated-005ced.svg)](https://onnxruntime.ai/)

An end-to-end continuous biometric authentication system recognizing individuals by their physical keystroke dynamics. Watches micro-pauses, hold times, and typing cadences turn into real-time identity verification powered by PyTorch deep metric learning, ONNX Runtime acceleration, and streaming WebSockets.

---

## Key Highlights & Resume Value

- **Deep Metric Learning Architecture:** Hybrid **1D-CNN (TCN) + Bidirectional GRU** projecting timing sequences into a 64-dimensional unit hypersphere trained via **Triplet Margin Loss** with cosine distance.
- **Continuous Real-Time Verification:** Asynchronous WebSocket streaming interface providing sub-15ms inference latency across sliding temporal buffers.
- **Explainability Engine:** Analyzes why typing cadence deviations occur (dwell duration shifts, inter-key pause variance, n-graph divergence).
- **Adversarial Attack Sandbox:** Built-in attack simulation suite testing system defense against automated mechanical bot replays, sluggish hunt-and-peck typists, rapid burst scripts, and stochastic noise.
- **Quantitative Biometric Benchmark Suite:** Implements biometric security evaluation standards: **Equal Error Rate (EER)**, **ROC Curves**, and **AUC** across genuine vs. impostor subject cohorts.
- **Production-Ready Engineering:** Docker multi-stage containerization (`Dockerfile` and `docker-compose.yml`), ONNX model export for low-resource CPU serving, GitHub Actions CI workflow, and full test suite with Pytest and Ruff.

---

## System Architecture

```
Keystroke Events (keydown / keyup)
        │  [performance.now() millisecond resolution]
        ▼
Feature Extraction Engine (`src/engine/features.py`)
  ├── Hold Time (t_up - t_down)
  ├── Flight Time / Micro-Pauses (t_down[i] - t_up[i-1])
  ├── Down-to-Down Latency (t_down[i] - t_down[i-1])
  └── Rolling Cadence (WPM)
        │
        ▼
Deep Biometric Network (`src/models/network.py`)
  ├── 1D Conv Layers: Receptive fields modeling short n-graph motor habits
  ├── Bidirectional GRU: Sequence modeling of phrasing cadence
  └── Hypersphere Projection: L2-normalized 64-dim embedding
        │
        ├── In-App Triplet Loss Fine-Tuning & Dynamic Thresholding (`src/models/synthetic.py`)
        └── ONNX Runtime Export (`models/model.onnx`)
        │
        ▼
FastAPI + WebSocket Stream Server (`src/server/app.py`)
  ├── REST Endpoints: Enrollment, Profiles, Verification, Benchmark, Attack Simulator
  └── WebSockets: `/ws/verify/{username}` streaming real-time confidence updates
        │
        ▼
Minimalist Web Interface (`static/`)
  ├── Verification Terminal (Inline telemetry, sparkline rhythm waveform)
  ├── Anomaly Diagnostic Bar (Explainability on mismatch triggers)
  ├── Adversarial Attack Sandbox (Bot replay, burst, and dwell simulations)
  └── Quantitative Benchmark Viewer (EER % calculation and interactive Canvas ROC curve)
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

## Running Tests & Linting

```bash
# Set Python Path & Run Test Suite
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
