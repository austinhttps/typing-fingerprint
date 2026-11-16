"""Core Biometric Matcher orchestrating inference, calibration, and live streaming evaluation."""

from typing import Any

import numpy as np
import torch
from torch import optim

from src.engine.features import FeatureExtractor
from src.models.network import TripletMarginLossCriterion, TypingFingerprintNet
from src.models.synthetic import SyntheticCadenceGenerator
from src.storage.profiles import ProfileStorage


class BiometricMatcher:
    """Manages enrollment training, reference embedding computation, and real-time live scoring."""

    def __init__(self, storage: ProfileStorage | None = None, model_path: str | None = None):
        self.device = torch.device("cpu")  # standard CPU inference for low-latency live web response
        self.model = TypingFingerprintNet(input_dim=5, embedding_dim=64).to(self.device)
        self.extractor = FeatureExtractor(max_seq_len=40)
        self.synthetic_gen = SyntheticCadenceGenerator(self.extractor)
        self.storage = storage or ProfileStorage()

        if model_path:
            self._load_weights(model_path)
        else:
            self.model.eval()

    def _load_weights(self, path: str):
        try:
            state_dict = torch.load(path, map_location=self.device)
            self.model.load_state_dict(state_dict)
            self.model.eval()
        except Exception as e:
            print(f"Warning: Could not load weights from {path}: {e}")

    def enroll_user(
        self,
        username: str,
        enrollment_events: list[dict[str, Any]],
        calibration_epochs: int = 15
    ) -> dict[str, Any]:
        """Enroll a user from calibration typing events and fine-tune model parameters for metric separation."""
        features = self.extractor.extract_features_from_events(enrollment_events)
        if len(features) < 15:
            raise ValueError(f"Insufficient keystrokes for enrollment ({len(features)} keystrokes). Minimum is 15.")

        # Compute baseline statistical profile
        holds = [f.hold_time for f in features]
        flights = [f.flight_time for f in features]
        latencies = [f.dd_latency for f in features]
        wpms = [f.cadence_wpm for f in features]

        stats = {
            "mean_hold": float(np.mean(holds)),
            "std_hold": float(np.std(holds)),
            "mean_flight": float(np.mean(flights)),
            "std_flight": float(np.std(flights)),
            "mean_dd": float(np.mean(latencies)),
            "mean_wpm": float(np.mean(wpms)),
            "total_keystrokes": len(features)
        }

        # Generate training pairs
        positives = self.synthetic_gen.generate_positive_variations(features, num_samples=18)
        negatives = self.synthetic_gen.generate_impostor_samples(features, num_samples=18)

        # Micro-calibration fine-tuning with Triplet Loss
        self.model.train()
        optimizer = optim.AdamW(self.model.parameters(), lr=1e-3, weight_decay=1e-4)
        criterion = TripletMarginLossCriterion(margin=0.25)

        anchor_tensor = self.extractor.to_tensor(features).to(self.device)

        for _ in range(calibration_epochs):
            for pos_t, neg_t in zip(positives, negatives):
                optimizer.zero_grad()
                a_emb = self.model(anchor_tensor)
                p_emb = self.model(pos_t.to(self.device))
                n_emb = self.model(neg_t.to(self.device))

                loss = criterion(a_emb, p_emb, n_emb)
                loss.backward()
                optimizer.step()

        self.model.eval()

        # Compute centroid embedding
        with torch.no_grad():
            emb_list = [self.model(anchor_tensor).cpu().numpy().squeeze(0)]
            for pos_t in positives[:8]:
                emb_list.append(self.model(pos_t.to(self.device)).cpu().numpy().squeeze(0))

            centroid = np.mean(np.array(emb_list), axis=0)
            centroid = centroid / np.linalg.norm(centroid)

            # Determine empirical verification threshold (default target similarity ~0.70 - 0.78)
            sims = [float(np.dot(centroid, e)) for e in emb_list]
            threshold = max(0.65, float(np.percentile(sims, 10) - 0.05))

        self.storage.save_profile(
            username=username,
            embedding_centroid=centroid,
            threshold=threshold,
            baseline_stats=stats,
            sample_count=len(features)
        )

        return {
            "username": username,
            "threshold": threshold,
            "baseline_stats": stats,
            "enrolled_keystrokes": len(features)
        }

    def verify_live(
        self,
        username: str,
        recent_events: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Perform real-time biometric verification against an enrolled identity profile."""
        profile = self.storage.get_profile(username)
        if not profile:
            return {
                "match": False,
                "confidence": 0.0,
                "similarity": 0.0,
                "threshold": 0.75,
                "error": f"Profile '{username}' not enrolled"
            }

        features = self.extractor.extract_features_from_events(recent_events)
        if len(features) < 5:
            return {
                "match": True,  # Warmup state
                "confidence": 50.0,
                "similarity": 0.5,
                "threshold": profile["threshold"],
                "status": "accumulating_keystrokes",
                "keystroke_count": len(features),
                "features_summary": None
            }

        tensor = self.extractor.to_tensor(features).to(self.device)
        with torch.no_grad():
            current_emb = self.model(tensor).cpu().numpy().squeeze(0)

        centroid = profile["embedding_centroid"]
        similarity = float(np.dot(centroid, current_emb))  # Cosine similarity on unit sphere
        threshold = profile["threshold"]

        # Map similarity to scaled 0 - 100% confidence gauge
        # similarity of 1.0 -> 100%, threshold -> 70%, < threshold scales towards 0%
        if similarity >= threshold:
            confidence = 70.0 + (similarity - threshold) / (1.0 - threshold + 1e-6) * 30.0
        else:
            confidence = max(0.0, (similarity / max(0.01, threshold)) * 70.0)

        match = bool(similarity >= threshold)

        recent_holds = [f.hold_time for f in features[-10:]]
        recent_flights = [f.flight_time for f in features[-10:]]
        recent_wpm = [f.cadence_wpm for f in features[-10:]]

        # Explainability diagnostics comparing recent cadence to baseline
        base_stats = profile.get("baseline_stats", {})
        cur_hold = float(np.mean(recent_holds))
        cur_flight = float(np.mean(recent_flights))
        base_hold = base_stats.get("mean_hold", cur_hold)
        base_flight = base_stats.get("mean_flight", cur_flight)

        hold_diff_pct = round(((cur_hold - base_hold) / max(1.0, base_hold)) * 100.0, 1)
        flight_diff_pct = round(((cur_flight - base_flight) / max(1.0, base_flight)) * 100.0, 1)

        reasons = []
        if abs(hold_diff_pct) > 35.0:
            reasons.append(f"Hold duration {'longer' if hold_diff_pct > 0 else 'shorter'} than baseline ({hold_diff_pct:+}%)")
        if abs(flight_diff_pct) > 40.0:
            reasons.append(f"Inter-key pauses {'slower' if flight_diff_pct > 0 else 'faster'} than baseline ({flight_diff_pct:+}%)")
        if not match and not reasons:
            reasons.append("High n-graph vector divergence from enrolled centroid")

        return {
            "match": match,
            "confidence": round(float(confidence), 1),
            "similarity": round(float(similarity), 3),
            "threshold": round(float(threshold), 3),
            "status": "verified" if match else "impostor_alert",
            "keystroke_count": len(features),
            "features_summary": {
                "avg_hold_ms": round(float(np.mean(recent_holds)), 1),
                "avg_flight_ms": round(float(np.mean(recent_flights)), 1),
                "current_wpm": round(float(np.mean(recent_wpm)), 1),
            },
            "explainability": {
                "hold_delta_pct": hold_diff_pct,
                "flight_delta_pct": flight_diff_pct,
                "anomaly_reasons": reasons if not match else []
            }
        }
