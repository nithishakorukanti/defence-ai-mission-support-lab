import numpy as np
import pandas as pd


def generate_dataset(rows: int = 14000, seed: int = 11) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    intel_confidence = rng.beta(4, 2, rows)
    supply_stability = rng.beta(3, 2.5, rows)
    terrain_complexity = rng.beta(2.2, 2.2, rows)
    signal_noise = rng.beta(2.0, 3.0, rows)
    unit_readiness = rng.beta(3.4, 2.1, rows)
    weather_severity = rng.beta(2.0, 3.2, rows)
    historical_success_rate = rng.beta(3.1, 2.4, rows)

    # Synthetic risk function for mission disruption probability.
    logit = (
        -1.25
        - 1.4 * intel_confidence
        - 1.1 * supply_stability
        + 1.0 * terrain_complexity
        + 1.25 * signal_noise
        - 1.2 * unit_readiness
        + 1.1 * weather_severity
        - 0.95 * historical_success_rate
    )

    risk_prob = 1 / (1 + np.exp(-logit))
    mission_disrupted = rng.binomial(1, risk_prob)

    return pd.DataFrame(
        {
            "intel_confidence": intel_confidence,
            "supply_stability": supply_stability,
            "terrain_complexity": terrain_complexity,
            "signal_noise": signal_noise,
            "unit_readiness": unit_readiness,
            "weather_severity": weather_severity,
            "historical_success_rate": historical_success_rate,
            "mission_disrupted": mission_disrupted,
        }
    )
