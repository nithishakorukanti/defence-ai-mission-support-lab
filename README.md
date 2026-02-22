# Defence AI Mission Support Lab (Faculty-aligned PoC)

A practical PoC aligned to Faculty's `Data Scientist` role (Defence).

## What this PoC demonstrates
- End-to-end project scoping and feasibility framing
- Bespoke algorithm delivery for high-stakes decision support
- Rigorous model validation and impact-oriented evaluation
- Human-centered explainability artifacts for non-technical stakeholders
- Deployable real-time inference API

## Stack
- Python, NumPy, pandas, scikit-learn
- Optional deep learning path with PyTorch (if installed)
- FastAPI for deployable scoring service

## Project structure
- `src/mission_ai/scoping.py` project feasibility and delivery planning helper
- `src/mission_ai/data_gen.py` synthetic mission dataset generation
- `src/mission_ai/train.py` model training and validation reports
- `src/mission_ai/explain.py` feature importance and narrative outputs
- `api/app.py` real-time risk scoring API

## Run locally
```bash
python -m venv .venv
.venv\\Scripts\\activate
pip install -r requirements.txt
python src/mission_ai/train.py
python src/mission_ai/explain.py
python src/mission_ai/scoping.py
uvicorn api.app:app --reload --port 8110
```

Open docs: `http://localhost:8110/docs`

## Example API request
`POST /assess`
```json
{
  "intel_confidence": 0.71,
  "supply_stability": 0.58,
  "terrain_complexity": 0.67,
  "signal_noise": 0.42,
  "unit_readiness": 0.75,
  "weather_severity": 0.35,
  "historical_success_rate": 0.61
}
```
