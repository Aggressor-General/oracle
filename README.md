# Oracle — Cross-Domain Event Prediction Engine

Probabilistic forecasting platform for head-to-head sports events.
MVP: football (soccer). Extensible to other sports via Domain Packs.

See [docs/PRD.md](docs/PRD.md) for the full Product Requirements Document.

## Team

| Dev | Owns | PRD Sections |
|-----|------|--------------|
| A   | Data & Feature Platform | A1–A8 |
| B   | Modeling & ML Engine | B0–B13 |
| C   | Application, API & Ops | C1–C8 |
| D   | Data Engineering (joins A) | A2b, A3b, A5b, A8b |

## Quickstart

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest