from __future__ import annotations

import json

import joblib
import pandas as pd
from sklearn.inspection import permutation_importance

from mission_ai.config import Paths


def run() -> None:
    paths = Paths()
    model = joblib.load(paths.model_file)
    df = pd.read_csv(paths.data_file)

    with open(paths.feature_file, "r", encoding="utf-8") as f:
        features = [line.strip() for line in f if line.strip()]

    X = df[features]
    y = df["mission_disrupted"]

    perm = permutation_importance(model, X, y, random_state=8, n_repeats=5)
    order = perm.importances_mean.argsort()[::-1]

    ranked = [
        {
            "feature": features[i],
            "importance": float(perm.importances_mean[i]),
            "interpretation": "Higher values increase risk" if features[i] in ["signal_noise", "terrain_complexity", "weather_severity"] else "Higher values reduce risk",
        }
        for i in order
    ]

    narrative = {
        "top_signal_summary": [
            "Signal noise and terrain complexity are major disruption drivers.",
            "Unit readiness and intel confidence are protective factors.",
            "Model outputs should support, not replace, operational decision-makers.",
        ],
        "feature_rankings": ranked,
    }

    with open(paths.explain_file, "w", encoding="utf-8") as f:
        json.dump(narrative, f, indent=2)

    print("Explainability summary written to reports/explainability_summary.json")


if __name__ == "__main__":
    run()
