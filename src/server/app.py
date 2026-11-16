"""FastAPI application providing REST endpoints and streaming WebSocket biometric verification."""

import os
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, WebSocket, WebSocketDisconnect, HTTPException
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

from src.storage.profiles import ProfileStorage
from src.engine.matcher import BiometricMatcher

app = FastAPI(title="Typing Fingerprint API", version="1.0.0")

# Initialize Storage & Matcher
storage = ProfileStorage(db_path="data/profiles.db")
matcher = BiometricMatcher(storage=storage)

# Mount static web UI assets
static_dir = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "static")
os.makedirs(static_dir, exist_ok=True)
app.mount("/static", StaticFiles(directory=static_dir), name="static")


class KeyEventPayload(BaseModel):
    type: str
    key: str
    code: str
    timestamp: float


class EnrollmentRequest(BaseModel):
    username: str
    events: List[KeyEventPayload]


class VerificationRequest(BaseModel):
    username: str
    events: List[KeyEventPayload]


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
async def enroll_user_profile(payload: EnrollmentRequest):
    """Enroll a user profile using submitted calibration keystrokes."""
    if not payload.username or len(payload.username.strip()) == 0:
        raise HTTPException(status_code=400, detail="Username is required")

    events = [ev.model_dump() for ev in payload.events]
    try:
        result = matcher.enroll_user(payload.username.strip(), events)
        return {"status": "success", "data": result}
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Enrollment failed: {str(e)}")


@app.post("/api/verify")
async def verify_keystrokes(payload: VerificationRequest):
    """Single-shot HTTP verification endpoint."""
    events = [ev.model_dump() for ev in payload.events]
    result = matcher.verify_live(payload.username, events)
    return result


@app.websocket("/ws/verify/{username}")
async def websocket_verify(websocket: WebSocket, username: str):
    """Live streaming WebSocket connection.
    
    Receives real-time keystroke batches and emits instant biometric similarity updates.
    """
    await websocket.accept()

    # Buffer of recent events for continuous sliding-window inference
    event_buffer: List[Dict[str, Any]] = []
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
