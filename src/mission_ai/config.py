from dataclasses import dataclass


@dataclass
class Paths:
    data_file: str = "data/mission_dataset.csv"
    model_file: str = "models/mission_risk_model.joblib"
    feature_file: str = "models/feature_columns.txt"
    eval_file: str = "reports/validation_report.json"
    explain_file: str = "reports/explainability_summary.json"
    scope_file: str = "reports/project_scope_plan.json"
