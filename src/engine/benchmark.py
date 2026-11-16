"""Biometric benchmark evaluation suite computing FAR, FRR, EER, and ROC curves."""

from typing import Any

import numpy as np
import torch
from sklearn.metrics import auc, roc_curve

from src.engine.features import KeystrokeFeature
from src.engine.matcher import BiometricMatcher


class BiometricEvaluator:
    """Computes False Accept Rate (FAR), False Reject Rate (FRR), and Equal Error Rate (EER)."""

    def __init__(self, matcher: BiometricMatcher):
        self.matcher = matcher
        self.extractor = matcher.extractor
        self.synthetic_gen = matcher.synthetic_gen

    def evaluate_benchmark(
        self,
        num_subjects: int = 10,
        samples_per_subject: int = 15,
        test_samples_per_subject: int = 20
    ) -> dict[str, Any]:
        """Runs a synthetic multi-subject biometric evaluation benchmark.

        Simulates enrolled authentic users vs diverse cross-subject impostors,
        calculating genuine and impostor similarity score distributions,
        ROC AUC, FAR, FRR, and Equal Error Rate (EER).
        """
        rng = np.random.RandomState(42)
        base_sentence = "the quick brown fox jumps over the lazy dog and types with unique cadence"

        # 1. Generate diverse base subjects with distinct timing profiles
        subjects: list[list[KeystrokeFeature]] = []
        for s in range(num_subjects):
            subject_features = []
            base_hold = rng.uniform(50.0, 130.0)
            base_flight = rng.uniform(30.0, 160.0)
            base_wpm = 60000.0 / ((base_hold + base_flight) * 5.0)

            for ch in base_sentence:
                h = max(15.0, rng.normal(base_hold, 12.0))
                f = max(-20.0, rng.normal(base_flight, 25.0))
                dd = h + max(10.0, f)
                wpm = max(10.0, rng.normal(base_wpm, 8.0))
                subject_features.append(KeystrokeFeature(
                    char_code=self.extractor.normalize_key_code(ch, f"Key{ch.upper()}"),
                    hold_time=float(h),
                    flight_time=float(f),
                    dd_latency=float(dd),
                    cadence_wpm=float(wpm)
                ))
            subjects.append(subject_features)

        # 2. Extract genuine and impostor similarity scores
        genuine_scores: list[float] = []
        impostor_scores: list[float] = []

        for s_idx, target_subj in enumerate(subjects):
            target_tensor = self.extractor.to_tensor(target_subj)
            with torch.no_grad():
                target_emb = self.matcher.model(target_tensor).cpu().numpy().squeeze(0)

            # Genuine test samples
            genuine_samples = self.synthetic_gen.generate_positive_variations(
                target_subj, num_samples=test_samples_per_subject, noise_std=0.08
            )
            with torch.no_grad():
                for sample_t in genuine_samples:
                    sample_emb = self.matcher.model(sample_t).cpu().numpy().squeeze(0)
                    sim = float(np.dot(target_emb, sample_emb))
                    genuine_scores.append(sim)

            # Impostor test samples: other subjects + synthetic impostor archetypes
            for other_idx, other_subj in enumerate(subjects):
                if other_idx == s_idx:
                    continue
                other_samples = self.synthetic_gen.generate_positive_variations(
                    other_subj, num_samples=max(2, test_samples_per_subject // (num_subjects - 1)), noise_std=0.1
                )
                with torch.no_grad():
                    for o_t in other_samples:
                        o_emb = self.matcher.model(o_t).cpu().numpy().squeeze(0)
                        sim = float(np.dot(target_emb, o_emb))
                        impostor_scores.append(sim)

        genuine_scores = np.array(genuine_scores, dtype=np.float32)
        impostor_scores = np.array(impostor_scores, dtype=np.float32)

        # 3. Compute ROC Curve, AUC, and Equal Error Rate (EER)
        y_true = np.concatenate([np.ones_like(genuine_scores), np.zeros_like(impostor_scores)])
        y_scores = np.concatenate([genuine_scores, impostor_scores])

        fpr, tpr, thresholds = roc_curve(y_true, y_scores)
        roc_auc = float(auc(fpr, tpr))
        fnr = 1.0 - tpr

        # EER occurs where FPR == FNR
        eer_idx = np.nanargmin(np.absolute(fpr - fnr))
        eer = float((fpr[eer_idx] + fnr[eer_idx]) / 2.0)
        optimal_threshold = float(thresholds[eer_idx])

        # Sample 10 points along the ROC curve for frontend rendering
        roc_points: list[dict[str, float]] = []
        step = max(1, len(fpr) // 15)
        for i in range(0, len(fpr), step):
            roc_points.append({
                "fpr": round(float(fpr[i]), 4),
                "tpr": round(float(tpr[i]), 4),
                "threshold": round(float(thresholds[i]), 3)
            })
        if roc_points[-1]["fpr"] != round(float(fpr[-1]), 4):
            roc_points.append({"fpr": round(float(fpr[-1]), 4), "tpr": round(float(tpr[-1]), 4), "threshold": 0.0})

        return {
            "num_subjects": num_subjects,
            "genuine_samples_evaluated": len(genuine_scores),
            "impostor_samples_evaluated": len(impostor_scores),
            "eer_percentage": round(eer * 100.0, 2),
            "roc_auc": round(roc_auc, 4),
            "optimal_threshold": round(optimal_threshold, 3),
            "genuine_score_mean": round(float(np.mean(genuine_scores)), 3),
            "impostor_score_mean": round(float(np.mean(impostor_scores)), 3),
            "roc_points": roc_points
        }
