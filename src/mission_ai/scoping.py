from __future__ import annotations

import json
from datetime import date

from mission_ai.config import Paths


def run() -> None:
    paths = Paths()

    scope = {
        "generated_on": str(date.today()),
        "project_objective": "Reduce mission disruption risk through human-centered AI decision support.",
        "delivery_phases": [
            {"phase": "Discovery and data audit", "duration_weeks": 2},
            {"phase": "Model development and validation", "duration_weeks": 4},
            {"phase": "Pilot deployment and impact review", "duration_weeks": 3},
        ],
        "feasibility_assessment": {
            "data_feasibility": "medium-high",
            "technical_feasibility": "high",
            "operational_adoption_risk": "medium",
        },
        "success_metrics": [
            "AUC >= 0.80 on holdout",
            "Actionability score from operators > 4/5",
            "Reduction in unplanned disruptions vs baseline",
        ],
        "governance_controls": [
            "Human-in-the-loop review on high-risk predictions",
            "Bias and drift checks on deployment windows",
            "Model card + deployment playbook maintained",
        ],
    }

    with open(paths.scope_file, "w", encoding="utf-8") as f:
        json.dump(scope, f, indent=2)

    print("Project scope plan written to reports/project_scope_plan.json")


if __name__ == "__main__":
    run()
