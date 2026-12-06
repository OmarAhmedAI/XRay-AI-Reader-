# 🩻 X-ray Multi-Agent Decision-Support

A multi-agent system that takes a **chest** or **bone-fracture** X-ray, classifies it with a trained model, shows *where the model looked* (SHAP) and explains the result in plain language (English/Arabic) — with a deterministic safety layer.

> ⚠️ Research/education demo. **Not a diagnosis**, not a medical device, not a substitute for a radiologist.

![architecture](docs/architecture.svg)

**Key principle:** the trained model predicts, SHAP localises, the LLM only *phrases* what those two already produced. The LLM sees a structured JSON payload (never the image or free user text), and a rule-based guard rejects any text with diagnosis/treatment language or numbers that are not in the payload.

## Data
| Dataset | Use |
|---|---|
| [NIH Chest X-rays](https://www.kaggle.com/datasets/nih-chest-xrays/data) | 14 thoracic findings, multi-label (labels are text-mined from reports → noisy) |
| [Fracture Multi-Region X-ray](https://www.kaggle.com/datasets/bmadushanirodrigo/fracture-multi-region-x-ray-data) | fractured / non-fractured across several body regions (train/val/test folders) |

## Quickstart
```bash
pip install -e ".[dev]"
cp .env.example .env            # optional: add ANTHROPIC_API_KEY for the LLM explainer
pytest -q                       # 24 tests
streamlit run app/streamlit_app.py
python -m xray_agent.cli some_xray.png --modality chest     # no UI
```
With `XRAY_BACKEND=mock` (default) everything runs on **fake predictions** so the team can develop in parallel. Without an API key the Explainer uses a deterministic template.

## Plugging in Member 2's model
Pick one (details and JSON examples in [docs/CONTRACTS.md](docs/CONTRACTS.md)):
1. **Python class** – subclass `BaseBackend`, then `XRAY_BACKEND=python:my_pkg.module:MyBackend`.
2. **Precomputed files** – JSON per image in `data/precomputed/`, then `XRAY_BACKEND=precomputed`.

## Configuration
| Variable | Default | Meaning |
|---|---|---|
| `XRAY_BACKEND` | `mock` | `mock` · `precomputed` · `python:<module>:<Class>` |
| `ANTHROPIC_API_KEY` | – | enables the LLM explainer |
| `LLM_MODEL` | `claude-sonnet-5-5` | explainer model |
| `POSITIVE_THRESHOLD` | `0.5` | decision threshold (Member 2 should calibrate per label) |
| `UNCERTAIN_MARGIN` | `0.10` | scores within ± margin of the threshold are flagged uncertain |
| `MAX_FINDINGS` | `2` | positive labels that get a SHAP explanation |

## Repository layout
```
src/xray_agent/   schemas.py (contracts) · graph.py (LangGraph) · agents/explainer.py · safety.py · backends/ · viz.py · cli.py
app/              streamlit_app.py
tests/            24 tests (unit + end-to-end with stub backends)
docs/             ARCHITECTURE · CONTRACTS · CONTRIBUTING · TESTING · PRESENTATION · project_plan.tsv
scripts/          bootstrap_github.sh
notebooks/        kaggle_demo.ipynb
```

## Known limitations
- Metrics, thresholds and SHAP quality come from Member 2; this repo does not train models.
- SHAP highlights model attention, **not** anatomy or pathology; location words are image-relative (left/right as displayed).
- NIH labels are noisy; the fracture set mixes body regions; both are small relative to clinical needs. No clinical validation.
- Upload formats: PNG/JPEG (no DICOM yet).
