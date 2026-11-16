"""Typing dynamics feature extraction and sequence preprocessing."""

from dataclasses import dataclass
from typing import List, Dict, Any, Optional
import numpy as np
import torch


@dataclass
class RawKeyEvent:
    """Represents a raw keystroke event with high precision timestamp."""
    key: str
    code: str
    event_type: str  # 'keydown' or 'keyup'
    timestamp: float  # ms precision from performance.now()


@dataclass
class KeystrokeFeature:
    """Extracted biometric features for an individual key press."""
    char_code: int       # ASCII / normalized key index (0-127)
    hold_time: float     # Keydown to Keyup duration (ms)
    flight_time: float   # Previous Keyup to current Keydown (ms, pause)
    dd_latency: float    # Previous Keydown to current Keydown (ms)
    cadence_wpm: float   # Instantaneous rolling words-per-minute estimate


class FeatureExtractor:
    """Extracts temporal biometric features from paired key events."""

    def __init__(self, max_seq_len: int = 50):
        self.max_seq_len = max_seq_len

    @staticmethod
    def normalize_key_code(key: str, code: str) -> int:
        """Map key/code to a standard integer index between 0 and 127."""
        if len(key) == 1:
            code_val = ord(key)
            if 0 <= code_val < 128:
                return code_val
        # Common special keys
        special_map = {
            "Space": 32,
            "Backspace": 8,
            "Enter": 13,
            "Tab": 9,
            "ShiftLeft": 16,
            "ShiftRight": 16,
            "Period": 46,
            "Comma": 44,
        }
        return special_map.get(code, 0)

    def extract_features_from_events(self, events: List[Dict[str, Any]]) -> List[KeystrokeFeature]:
        """Convert a sequence of raw keydown/keyup dictionaries into KeystrokeFeatures.
        
        Matches each keydown with its corresponding keyup to determine hold time,
        and computes inter-key flight times and down-to-down latencies.
        """
        features: List[KeystrokeFeature] = []
        pending_downs: Dict[str, float] = {}  # key/code -> down_timestamp
        completed_keys: List[Dict[str, Any]] = []

        for ev in events:
            ev_type = ev.get("type", ev.get("event_type", ""))
            key = ev.get("key", "")
            code = ev.get("code", key)
            t = float(ev.get("timestamp", 0.0))
            key_id = f"{code}_{key}"

            if ev_type == "keydown":
                if key_id not in pending_downs:
                    pending_downs[key_id] = t
            elif ev_type == "keyup":
                if key_id in pending_downs:
                    down_t = pending_downs.pop(key_id)
                    hold_time = max(1.0, min(2000.0, t - down_t))
                    completed_keys.append({
                        "key": key,
                        "code": code,
                        "down_t": down_t,
                        "up_t": t,
                        "hold_time": hold_time
                    })

        # Sort completed keystrokes strictly by down timestamp
        completed_keys.sort(key=lambda x: x["down_t"])

        prev_down_t: Optional[float] = None
        prev_up_t: Optional[float] = None

        for k in completed_keys:
            cur_down = k["down_t"]
            cur_up = k["up_t"]
            hold = k["hold_time"]

            if prev_down_t is not None:
                dd = max(1.0, min(3000.0, cur_down - prev_down_t))
            else:
                dd = hold

            if prev_up_t is not None:
                flight = max(-500.0, min(3000.0, cur_down - prev_up_t))
            else:
                flight = 0.0

            # Approximate instantaneous WPM based on dd latency
            cadence = (60000.0 / (dd * 5.0)) if dd > 0 else 0.0
            cadence = min(250.0, cadence)

            features.append(KeystrokeFeature(
                char_code=self.normalize_key_code(k["key"], k["code"]),
                hold_time=float(hold),
                flight_time=float(flight),
                dd_latency=float(dd),
                cadence_wpm=float(cadence)
            ))

            prev_down_t = cur_down
            prev_up_t = cur_up

        return features

    def to_tensor(self, features: List[KeystrokeFeature]) -> torch.Tensor:
        """Convert a list of KeystrokeFeatures to normalized tensor shape (1, seq_len, 5).
        
        Feature vector per keystroke:
        [normalized_char_code, norm_hold_time, norm_flight_time, norm_dd_latency, norm_wpm]
        """
        if not features:
            return torch.zeros((1, self.max_seq_len, 5), dtype=torch.float32)

        # Truncate or take the most recent max_seq_len
        target_features = features[-self.max_seq_len:]
        seq_len = len(target_features)

        arr = np.zeros((self.max_seq_len, 5), dtype=np.float32)
        for i, f in enumerate(target_features):
            idx = self.max_seq_len - seq_len + i  # right align with zero padding on left
            arr[idx, 0] = f.char_code / 127.0
            arr[idx, 1] = np.log1p(max(0.0, f.hold_time)) / 8.0     # ~ln(2000)/8
            arr[idx, 2] = np.log1p(max(0.0, f.flight_time + 500.0)) / 8.0
            arr[idx, 3] = np.log1p(max(0.0, f.dd_latency)) / 8.0
            arr[idx, 4] = f.cadence_wpm / 200.0

        return torch.tensor(arr, dtype=torch.float32).unsqueeze(0)
