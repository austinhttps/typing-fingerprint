"""FastAPI application providing REST endpoints and streaming WebSocket biometric verification."""

import os
import re
import time
from typing import Any

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator

from src.engine.benchmark import BiometricEvaluator
from src.engine.matcher import BiometricMatcher
from src.engine.simulator import ImpostorAttackSimulator
from src.storage.profiles import ProfileStorage

app = FastAPI(title="Typing Fingerprint API", version="1.0.0")

# Standard production CORS setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize Storage & Matcher
storage = ProfileStorage(db_path="data/profiles.db")
matcher = BiometricMatcher(storage=storage)
evaluator = BiometricEvaluator(matcher=matcher)

# Simple IP-based in-memory rate limiter for enrollment calls (max 10 enrollments per min)
enroll_rate_limits: dict[str, list[float]] = {}


def check_rate_limit(client_ip: str, limit: int = 10, window: float = 60.0):
    now = time.time()
    timestamps = enroll_rate_limits.setdefault(client_ip, [])
    # Filter timestamps within window
    timestamps = [t for t in timestamps if now - t < window]
    enroll_rate_limits[client_ip] = timestamps
    if len(timestamps) >= limit:
        raise HTTPException(
            status_code=429,
            detail="Too many enrollment requests. Please wait a minute before trying again."
        )
    timestamps.append(now)


# Mount static web UI assets
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class KeyEventPayload(BaseModel):
    type: str = Field(..., max_length=16)
    key: str = Field(..., max_length=32)
    code: str = Field(..., max_length=32)
    timestamp: float


class EnrollmentRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=24)
    events: list[KeyEventPayload] = Field(..., min_length=15, max_length=500)

    @field_validator("username")
    @classmethod
    def validate_username(cls, v: str) -> str:
        v = v.strip()
        if not re.match(r"^[a-zA-Z0-9_-]+$", v):
            raise ValueError("Username may only contain letters, numbers, underscores, and hyphens.")
        return v


class VerificationRequest(BaseModel):
    username: str = Field(..., min_length=2, max_length=24)
    events: list[KeyEventPayload] = Field(..., max_length=500)


class ProfileExportItem(BaseModel):
    username: str
    sample_count: int
    threshold: float
    baseline_stats: dict[str, Any]
    embedding_centroid: list[float]


class ProfileImportRequest(BaseModel):
    profiles: list[ProfileExportItem]


@app.get("/")
async def get_index():
    """Serve the single-page application index."""
    index_path = os.path.join(static_dir, "index.html")
    if os.path.exists(index_path):
        return FileResponse(index_path)
    return {"message": "Typing Fingerprint Web UI loading..."}


@app.get("/api/profiles")
async def list_profiles():
    """List all enrolled user profiles."""
    profiles = storage.list_profiles()
    details = []
    for username in profiles:
        prof = storage.get_profile(username)
        if prof:
            details.append({
                "username": prof["username"],
                "sample_count": prof["sample_count"],
                "threshold": prof["threshold"],
                "baseline_stats": prof["baseline_stats"],
                "created_at": prof["created_at"]
            })
    return {"profiles": details}


@app.get("/api/profiles/export")
async def export_profiles():
    """Export all profiles as JSON for backup and cloud persistence."""
    import numpy as np

    usernames = storage.list_profiles()
    exported = []
    for u in usernames:
        prof = storage.get_profile(u)
        if prof:
            centroid = prof["embedding_centroid"]
            if isinstance(centroid, np.ndarray):
                centroid = centroid.tolist()
            exported.append({
                "username": prof["username"],
                "sample_count": prof["sample_count"],
                "threshold": prof["threshold"],
                "baseline_stats": prof["baseline_stats"],
                "embedding_centroid": centroid
            })
    return {"profiles": exported}


@app.post("/api/profiles/import")
async def import_profiles(payload: ProfileImportRequest):
    """Import profiles from JSON backup."""
    import numpy as np

    imported_count = 0
    for p in payload.profiles:
        centroid = np.array(p.embedding_centroid, dtype=np.float32)
        storage.save_profile(
            username=p.username,
            embedding_centroid=centroid,
            threshold=p.threshold,
            baseline_stats=p.baseline_stats,
            sample_count=p.sample_count
        )
        imported_count += 1
    return {"status": "imported", "count": imported_count}


@app.get("/api/profiles/{username}")
async def get_profile(username: str):
    """Retrieve details for a specific user profile."""
    prof = storage.get_profile(username)
    if not prof:
        raise HTTPException(status_code=404, detail="Profile not found")
    return {
        "username": prof["username"],
        "sample_count": prof["sample_count"],
        "threshold": prof["threshold"],
        "baseline_stats": prof["baseline_stats"],
        "created_at": prof["created_at"]
    }


@app.delete("/api/profiles/{username}")
async def delete_profile(username: str):
    """Delete an enrolled user profile."""
    success = storage.delete_profile(username)
    if not success:
        raise HTTPException(status_code=404, detail="Profile not found")
    return {"status": "deleted", "username": username}


@app.post("/api/enroll")
async def enroll_user_profile(payload: EnrollmentRequest, request: Request):
    """Enroll a user profile using submitted calibration keystrokes."""
    client_ip = request.client.host if request.client else "127.0.0.1"
    check_rate_limit(client_ip)

    events = [ev.model_dump() for ev in payload.events]
    try:
        result = matcher.enroll_user(payload.username.strip(), events)
        return {"status": "success", "data": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {e!s}")


@app.post("/api/verify")
async def verify_keystrokes(payload: VerificationRequest):
    """Single-shot HTTP verification endpoint."""
    events = [ev.model_dump() for ev in payload.events]
    result = matcher.verify_live(payload.username, events)
    return result


@app.get("/api/benchmark")
async def run_benchmark():
    """Run quantitative biometric evaluation calculating FAR, FRR, EER, and ROC curve."""
    result = evaluator.evaluate_benchmark(num_subjects=6, test_samples_per_subject=12)
    return result


@app.get("/api/simulate-attack/{attack_type}")
async def simulate_attack(attack_type: str):
    """Generate synthetic adversarial keystroke attack telemetry."""
    valid_attacks = ["bot_replay", "sluggish_impostor", "rapid_burst", "random_noise"]
    if attack_type not in valid_attacks:
        raise HTTPException(status_code=400, detail=f"Invalid attack type. Choose from: {valid_attacks}")
    events = ImpostorAttackSimulator.generate_attack_payload(attack_type)
    return {"attack_type": attack_type, "events": events}


@app.websocket("/ws/verify/{username}")
async def websocket_verify(websocket: WebSocket, username: str):
    """Live streaming WebSocket connection.

    Receives real-time keystroke batches and emits instant biometric similarity updates.
    """
    await websocket.accept()

    # Buffer of recent events for continuous sliding-window inference
    event_buffer: list[dict[str, Any]] = []
    MAX_BUFFER_SIZE = 120

    try:
        while True:
            data = await websocket.receive_json()
            msg_type = data.get("type", "keystroke")

            if msg_type == "reset":
                event_buffer.clear()
                await websocket.send_json({
                    "type": "status",
                    "status": "buffer_cleared",
                    "confidence": 50.0,
                    "similarity": 0.5
                })
                continue

            if msg_type == "keystroke":
                ev = data.get("event")
                if ev:
                    event_buffer.append(ev)
                    if len(event_buffer) > MAX_BUFFER_SIZE:
                        event_buffer = event_buffer[-MAX_BUFFER_SIZE:]

                    # Evaluate live similarity
                    result = matcher.verify_live(username, event_buffer)
                    await websocket.send_json({
                        "type": "verification_update",
                        "username": username,
                        "result": result
                    })
    except WebSocketDisconnect:
        pass
    except Exception as e:
        try:
            await websocket.send_json({"type": "error", "message": str(e)})
        except Exception:
            pass
