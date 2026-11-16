"""Generates realistic synthetic keystroke variations for positive calibration and negative impostors."""

import numpy as np
import torch
from typing import List
from src.engine.features import KeystrokeFeature, FeatureExtractor


class SyntheticCadenceGenerator:
    """Generates synthetic biometric samples by modeling human motor-variability."""

    def __init__(self, extractor: FeatureExtractor):
        self.extractor = extractor

    def generate_positive_variations(
        self,
        base_features: List[KeystrokeFeature],
        num_samples: int = 10,
        noise_std: float = 0.08
    ) -> List[torch.Tensor]:
        """Generate within-subject positive samples with natural biological jitter."""
        samples = []
        for _ in range(num_samples):
            varied = []
            jitter_scale = np.random.normal(1.0, 0.05)  # slight global pace fluctuation
            for f in base_features:
                h_jitter = max(10.0, f.hold_time * jitter_scale * np.random.normal(1.0, noise_std))
                f_jitter = f.flight_time * jitter_scale + np.random.normal(0.0, 15.0)
                dd_jitter = max(20.0, f.dd_latency * jitter_scale * np.random.normal(1.0, noise_std))
                wpm_jitter = max(5.0, f.cadence_wpm * (1.0 / jitter_scale))

                varied.append(KeystrokeFeature(
                    char_code=f.char_code,
                    hold_time=h_jitter,
                    flight_time=f_jitter,
                    dd_latency=dd_jitter,
                    cadence_wpm=wpm_jitter
                ))
            samples.append(self.extractor.to_tensor(varied))
        return samples

    def generate_impostor_samples(
        self,
        base_features: List[KeystrokeFeature],
        num_samples: int = 15
    ) -> List[torch.Tensor]:
        """Generate out-of-subject impostor samples with distinctly different motor dynamics."""
        impostors = []
        for _ in range(num_samples):
            # Impostor Archetypes:
            # 1. Hunt-and-peck typist (long flights, erratic pauses, short holds)
            # 2. Fast burst typist (extreme key overlaps, short flights)
            # 3. Sluggish typist (heavy hold times, dragging pace)
            archetype = np.random.choice(["hunt_peck", "fast_burst", "sluggish", "inverted"])
            varied = []

            if archetype == "hunt_peck":
                speed_mult = np.random.uniform(2.0, 3.5)
                for f in base_features:
                    varied.append(KeystrokeFeature(
                        char_code=f.char_code,
                        hold_time=f.hold_time * np.random.uniform(0.7, 1.2),
                        flight_time=f.flight_time * speed_mult + np.random.uniform(150, 400),
                        dd_latency=f.dd_latency * speed_mult + 200,
                        cadence_wpm=max(10, f.cadence_wpm * 0.4)
                    ))
            elif archetype == "fast_burst":
                speed_mult = np.random.uniform(0.35, 0.6)
                for f in base_features:
                    varied.append(KeystrokeFeature(
                        char_code=f.char_code,
                        hold_time=max(20.0, f.hold_time * speed_mult),
                        flight_time=f.flight_time * speed_mult - 40.0,
                        dd_latency=max(30.0, f.dd_latency * speed_mult),
                        cadence_wpm=min(180, f.cadence_wpm * 2.2)
                    ))
            elif archetype == "sluggish":
                for f in base_features:
                    varied.append(KeystrokeFeature(
                        char_code=f.char_code,
                        hold_time=f.hold_time * np.random.uniform(1.8, 3.0),
                        flight_time=f.flight_time * np.random.uniform(1.4, 2.2),
                        dd_latency=f.dd_latency * np.random.uniform(1.6, 2.5),
                        cadence_wpm=max(15, f.cadence_wpm * 0.5)
                    ))
            else:  # randomized timing reshuffle
                for f in base_features:
                    varied.append(KeystrokeFeature(
                        char_code=f.char_code,
                        hold_time=np.random.uniform(50.0, 220.0),
                        flight_time=np.random.uniform(-30.0, 350.0),
                        dd_latency=np.random.uniform(80.0, 450.0),
                        cadence_wpm=np.random.uniform(25.0, 95.0)
                    ))

            impostors.append(self.extractor.to_tensor(varied))
        return impostors
