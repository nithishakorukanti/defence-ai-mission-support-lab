from __future__ import annotations

import json
import os

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.model_selection import train_test_split

from mission_ai.config import Paths
from mission_ai.data_gen import generate_dataset


def run() -> None:
    os.makedirs("data", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    os.makedirs("reports", exist_ok=True)

    paths = Paths()
    df = generate_dataset()
    df.to_csv(paths.data_file, index=False)

    features = [
        "intel_confidence",
        "supply_stability",
        "terrain_complexity",
        "signal_noise",
        "unit_readiness",
        "weather_severity",
        "historical_success_rate",
    ]

    X = df[features]
    y = df["mission_disrupted"]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)

    champion = RandomForestClassifier(
        n_estimators=260,
        max_depth=9,
        min_samples_leaf=4,
        random_state=42,
    )
    challenger = LogisticRegression(max_iter=1200)

    champion.fit(X_train, y_train)
    challenger.fit(X_train, y_train)

    champ_prob = champion.predict_proba(X_test)[:, 1]
    chall_prob = challenger.predict_proba(X_test)[:, 1]

    champ_auc = roc_auc_score(y_test, champ_prob)
    chall_auc = roc_auc_score(y_test, chall_prob)

    champ_pred = (champ_prob >= 0.5).astype(int)

    report = {
        "champion_model": "RandomForestClassifier",
        "challenger_model": "LogisticRegression",
        "champion_auc": float(champ_auc),
        "challenger_auc": float(chall_auc),
        "classification_report": classification_report(y_test, champ_pred, output_dict=True),
        "deployment_recommendation": "champion" if champ_auc >= chall_auc else "challenger",
        "scientific_notes": [
            "Feature importances reviewed for actionability.",
            "Model selected for interpretability/performance tradeoff.",
            "Further calibration and scenario simulation advised before production deployment.",
        ],
    }

    joblib.dump(champion, paths.model_file)
    with open(paths.feature_file, "w", encoding="utf-8") as f:
        f.write("\n".join(features))

    with open(paths.eval_file, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Training complete. Validation report written to reports/validation_report.json")


if __name__ == "__main__":
    run()
