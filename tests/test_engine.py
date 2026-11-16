"""Unit and integration tests for typing dynamics engine and biometric models."""

import pytest
import numpy as np
import torch
from src.engine.features import FeatureExtractor, KeystrokeFeature
from src.models.network import TypingFingerprintNet, TripletMarginLossCriterion
from src.models.synthetic import SyntheticCadenceGenerator
from src.storage.profiles import ProfileStorage
from src.engine.matcher import BiometricMatcher


@pytest.fixture
def sample_key_events():
    """Generates synthetic sequence of paired keydown / keyup events."""
    events = []
    base_time = 1000.0
    text = "the quick brown fox jumps over the lazy dog"
    for i, char in enumerate(text):
        down_t = base_time + (i * 120.0)
        up_t = down_t + 65.0  # 65ms hold time
        events.append({"type": "keydown", "key": char, "code": f"Key{char.upper()}", "timestamp": down_t})
        events.append({"type": "keyup", "key": char, "code": f"Key{char.upper()}", "timestamp": up_t})
    return events


def test_feature_extraction(sample_key_events):
    extractor = FeatureExtractor(max_seq_len=40)
    features = extractor.extract_features_from_events(sample_key_events)

    assert len(features) > 20
    assert all(isinstance(f, KeystrokeFeature) for f in features)
    assert 60.0 <= features[0].hold_time <= 70.0

    tensor = extractor.to_tensor(features)
    assert tensor.shape == (1, 40, 5)
    assert not torch.isnan(tensor).any()


def test_typing_fingerprint_net():
    model = TypingFingerprintNet(input_dim=5, embedding_dim=64)
    dummy_input = torch.randn(4, 40, 5)
    output = model(dummy_input)

    assert output.shape == (4, 64)
    # Check L2 normalization (norm should be ~1.0)
    norms = torch.norm(output, p=2, dim=-1)
    assert torch.allclose(norms, torch.ones_like(norms), atol=1e-4)


def test_triplet_margin_loss():
    criterion = TripletMarginLossCriterion(margin=0.2)
    anchor = torch.tensor([[1.0, 0.0]], dtype=torch.float32)
    pos = torch.tensor([[0.99, 0.01]], dtype=torch.float32)
    neg = torch.tensor([[0.0, 1.0]], dtype=torch.float32)

    loss = criterion(anchor, pos, neg)
    assert loss.item() >= 0.0


def test_profile_storage(tmp_path):
    db_file = str(tmp_path / "test_profiles.db")
    storage = ProfileStorage(db_file)

    centroid = np.random.randn(64).astype(np.float32)
    centroid /= np.linalg.norm(centroid)

    storage.save_profile("alice", centroid, 0.75, {"mean_hold": 72.0}, 50)
    assert "alice" in storage.list_profiles()

    prof = storage.get_profile("alice")
    assert prof is not None
    assert prof["username"] == "alice"
    assert prof["threshold"] == 0.75
    assert np.allclose(prof["embedding_centroid"], centroid, atol=1e-5)

    storage.delete_profile("alice")
    assert "alice" not in storage.list_profiles()


def test_biometric_matcher_enroll_and_verify(tmp_path, sample_key_events):
    db_file = str(tmp_path / "matcher_test.db")
    storage = ProfileStorage(db_file)
    matcher = BiometricMatcher(storage=storage)

    enroll_result = matcher.enroll_user("test_user", sample_key_events, calibration_epochs=5)
    assert enroll_result["username"] == "test_user"
    assert enroll_result["enrolled_keystrokes"] > 15

    # Test verification with same cadence events
    verify_match = matcher.verify_live("test_user", sample_key_events[-30:])
    assert verify_match["match"] is True
    assert verify_match["confidence"] >= 65.0

    # Test verification with heavily altered impostor cadence
    impostor_events = []
    for ev in sample_key_events[-30:]:
        impostor_events.append({
            "type": ev["type"],
            "key": ev["key"],
            "code": ev["code"],
            # Multiply intervals 4x to simulate strange unnatural pace
            "timestamp": ev["timestamp"] * 4.0 if ev["type"] == "keyup" else ev["timestamp"] * 2.5
        })

    impostor_result = matcher.verify_live("test_user", impostor_events)
    assert "confidence" in impostor_result
