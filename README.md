# Typing Fingerprint — Real-Time Keystroke Biometrics

Recognize users by the rhythm of their keystrokes. Watch micro-pauses, hold times, and typing cadences turn into an instant, live identity match powered by PyTorch deep metric learning.

---

## Architecture Overview

1. **Temporal Biometrics Engine (`src/engine/features.py`):**
   - Captures high-precision browser timestamps via `performance.now()`.
   - Extracts:
     - **Hold Time ($H_i$):** Keydown to Keyup press duration.
     - **Flight Time ($F_i$):** Inter-key pause from previous Keyup to current Keydown.
     - **Down-to-Down Latency ($DD_i$):** Keydown to Keydown elapsed time.
     - **Cadence / WPM:** Rolling typing pace estimate.

2. **PyTorch Deep Metric Learning Model (`src/models/network.py`):**
   - **Temporal Convolutional Network (1D-CNN):** Receptive fields extracting short n-graph motor habits.
   - **Bi-directional GRU:** Recurrent sequence layers modeling long-range rhythm phrasing and inter-word cadences.
   - **Hypersphere Projection:** L2-normalized 64-dimensional embedding space optimized using Triplet Margin Loss with cosine distance.

3. **Synthetic Calibration & Pretraining (`src/models/synthetic.py`):**
   - Generates realistic biological jitter for within-subject calibration samples.
   - Generates realistic out-of-subject impostor profiles (hunt-and-peck typists, rapid burst typists, sluggish typists).

4. **FastAPI Web & WebSocket Server (`src/server/app.py`):**
   - Full REST API for profile enrollment, listing, and deletion.
   - High-throughput WebSocket stream (`/ws/verify/{username}`) delivering real-time biometric confidence updates on sliding keystroke buffers.

5. **Live Visualizer Web UI (`static/`):**
   - Zero-build modern frontend with dark terminal-aesthetic styling.
   - Real-time SVG confidence speedometer and anomaly status badge.
   - Canvas-rendered rhythm waveform tracking hold and flight latency sparklines.

---

## Quickstart

### 1. Installation
Ensure Python 3.10+ is installed:
```powershell
python -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt
```

### 2. Run Application
```powershell
.\.venv\Scripts\python main.py
```
Open your browser to: **`http://127.0.0.1:8000`**

### 3. Usage
1. Click **Enroll Profile**, enter a username, and type the calibration sentence at your natural pace.
2. Click **Train & Enroll Profile**. The neural network fine-tunes a personalized identity centroid and dynamic verification threshold.
3. Switch to **Live Verification** and type freely. Watch the confidence gauge and rhythm waveform adapt live!
4. **Test Anomaly Detection:** Try typing one-handed, pausing erratically, or let another person type to see the system trigger an **IMPOSTOR DETECTED** alert in real time.

---

## Running Automated Tests
```powershell
$env:PYTHONPATH="."
.\.venv\Scripts\pytest tests/
```
