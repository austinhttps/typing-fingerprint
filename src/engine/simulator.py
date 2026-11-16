"""Generator of simulated adversarial attack payloads and keystroke spoofing events."""

import time
from typing import Any

import numpy as np


class ImpostorAttackSimulator:
    """Generates synthetic adversarial attack streams to stress-test biometric matching."""

    @staticmethod
    def generate_attack_payload(attack_type: str, text: str = "The quick brown fox jumps over the lazy dog") -> list[dict[str, Any]]:
        """Generate simulated keystroke event payloads for distinct attack vectors.

        Attack Types:
        - 'bot_replay': Mechanized robotic typing with static invariant delta timings (zero human jitter).
        - 'sluggish_impostor': Heavy dwell times and slow dragging transition pauses.
        - 'rapid_burst': Erratic high-speed burst overlaps mimicking a bot script with random spikes.
        - 'random_noise': Uncorrelated stochastic pauses.
        """
        events: list[dict[str, Any]] = []
        base_t = time.time() * 1000.0

        if attack_type == "bot_replay":
            # Fixed mechanical cadence: precisely 50ms hold, 50ms flight
            cur_t = base_t
            for ch in text:
                events.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t})
                events.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t + 50.0})
                cur_t += 100.0

        elif attack_type == "sluggish_impostor":
            cur_t = base_t
            for ch in text:
                hold = np.random.uniform(220.0, 360.0)
                flight = np.random.uniform(250.0, 500.0)
                events.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t})
                events.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t + hold})
                cur_t += hold + flight

        elif attack_type == "rapid_burst":
            cur_t = base_t
            for ch in text:
                hold = np.random.uniform(20.0, 45.0)
                flight = np.random.uniform(-15.0, 30.0)
                events.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t})
                events.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t + hold})
                cur_t += max(20.0, hold + flight)

        else:  # random_noise
            cur_t = base_t
            for ch in text:
                hold = np.random.uniform(40.0, 200.0)
                flight = np.random.uniform(10.0, 300.0)
                events.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t})
                events.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": cur_t + hold})
                cur_t += hold + flight

        return events
