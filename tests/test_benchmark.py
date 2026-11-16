"""Tests for the quantitative benchmark evaluator, attack simulator, and explainability engine."""

from src.engine.benchmark import BiometricEvaluator
from src.engine.matcher import BiometricMatcher
from src.engine.simulator import ImpostorAttackSimulator
from src.storage.profiles import ProfileStorage


def test_impostor_attack_simulator():
    for attack in ["bot_replay", "sluggish_impostor", "rapid_burst", "random_noise"]:
        events = ImpostorAttackSimulator.generate_attack_payload(attack, "hello world")
        assert len(events) > 10
        assert events[0]["type"] == "keydown"
        assert events[1]["type"] == "keyup"


def test_biometric_evaluator(tmp_path):
    storage = ProfileStorage(str(tmp_path / "bm_test.db"))
    matcher = BiometricMatcher(storage=storage)
    evaluator = BiometricEvaluator(matcher=matcher)

    results = evaluator.evaluate_benchmark(num_subjects=3, test_samples_per_subject=5)
    assert "eer_percentage" in results
    assert "roc_auc" in results
    assert "roc_points" in results
    assert results["roc_auc"] >= 0.50
    assert len(results["roc_points"]) > 0


def test_explainability_in_verification(tmp_path):
    storage = ProfileStorage(str(tmp_path / "explain_test.db"))
    matcher = BiometricMatcher(storage=storage)

    # Enroll base profile
    events = []
    base_t = 1000.0
    for i, ch in enumerate("test phrase for explainability testing"):
        down = base_t + (i * 100.0)
        up = down + 50.0
        events.append({"type": "keydown", "key": ch, "code": f"Key{ch.upper()}", "timestamp": down})
        events.append({"type": "keyup", "key": ch, "code": f"Key{ch.upper()}", "timestamp": up})

    matcher.enroll_user("explain_user", events, calibration_epochs=3)

    # Generate an attack stream
    attack_events = ImpostorAttackSimulator.generate_attack_payload("sluggish_impostor", "test phrase")
    verify_result = matcher.verify_live("explain_user", attack_events)

    assert "explainability" in verify_result
    assert "anomaly_reasons" in verify_result["explainability"]
