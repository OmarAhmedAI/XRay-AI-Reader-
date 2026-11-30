# Imaging Reader — AI Medical Chest X-Ray Triage System

An end-to-end, bilingual (**English & Arabic**) AI-assisted educational and clinical triage-support system combining structured patient intake, PyTorch chest X-ray classification, verifiable Medical RAG with citation validation, safety-guarded explanation generation, LangGraph orchestration, a FastAPI backend, and a responsive web dashboard.

> **Medical Disclaimer:** This system is an AI-assisted educational and clinical decision-support tool, **NOT** an autonomous medical diagnostic system. Reference CNN scope is pediatric chest X-rays (ages 1–5, `NORMAL` vs. `PNEUMONIA` only).

---

## System Architecture

```
Web UI (frontend/) ──► FastAPI Backend (backend/) ──► LangGraph Orchestrator (orchestrator/)
                                                                │
   ┌────────────────────────────────────────────────────────────┘
   ▼
[1. intake_agent/] ──► [2. cnn_model/] ──► [3. medical_rag/] ──► [4. explainer_agent/]
   EN/AR Intake &         PyTorch CNN         ChromaDB +            Bilingual Summary,
   Emergency Check        (NORMAL/PNEUMONIA)  Citation Validation   Limitations & Next Step
```

### Project Modules

- [`intake_agent/`](file:///d:/project%20excel/intake_agent/__init__.py) — Bilingual EN/AR clinical feature extraction, validation, and emergency symptom detection.
- [`cnn_model/`](file:///d:/project%20excel/cnn_model/__init__.py) — PyTorch `ChestXRayCNN` / `ResNet18`, leakage-free `train`/`val`/`test` validation, training-only augmentation, evaluation metrics, and `ChestXRayPredictor`.
- [`medical_rag/`](file:///d:/project%20excel/medical_rag/__init__.py) — PyMuPDF ingestion, multilingual SentenceTransformers (`paraphrase-multilingual-MiniLM-L12-v2`), persistent ChromaDB store (91 chunks from 7 verifiable sources), strict citation validation, and clinical safeguards.
- [`explainer_agent/`](file:///d:/project%20excel/explainer_agent/__init__.py) — Bilingual structured explanation generator with conflict detection, low-confidence warnings, and deterministic safety fallback.
- [`integration/`](file:///d:/project%20excel/integration/__init__.py) — Unified Pydantic v2 contracts (`CNNPredictorProtocol`, `CNNPredictionResult`, `TriagePipelineResponse`).
- [`orchestrator/`](file:///d:/project%20excel/orchestrator/__init__.py) — Compiled `langgraph.graph.StateGraph` with conditional routing, per-node execution tracing, emergency preservation, and `model_unavailable` handling when no checkpoint is present.
- [`backend/`](file:///d:/project%20excel/backend/__init__.py) — FastAPI REST API (`/api/v1/health`, `/api/v1/triage`, `/api/v1/intake`, `/api/v1/history`, `/docs`).
- [`frontend/`](file:///d:/project%20excel/frontend/index.html) — Responsive English/Arabic (LTR/RTL) medical triage dashboard.

---

## Quick Start

### 1. Installation

```bash
pip install -r requirements.txt
cp .env.example .env
```

### 2. Build the Medical RAG Knowledge Base

```bash
python scripts/fetch_medical_sources.py
python scripts/build_knowledge_base.py --reindex
```

### 3. Add the Trained CNN Checkpoint (from Google Colab)

Copy `best_model.pt` from `Google Drive/MyDrive/ImagingReader/models/best_model.pt` to `data/checkpoints/best_model.pt` (or set `CHEST_XRAY_CHECKPOINT_PATH`).
To train on Colab T4 GPU, see [docs/colab_training_guide.md](file:///d:/project%20excel/docs/colab_training_guide.md).

### 4. Run Backend & React Frontend (Live Demo)

**Terminal 1 — FastAPI Backend (`http://localhost:8000`):**

```bash
uvicorn backend.app:app --host 0.0.0.0 --port 8000
```

**Terminal 2 — React + Vite Dashboard (`http://localhost:5173`):**

```bash
cd frontend_react
npm.cmd install
npm.cmd run dev
```

- **React Live Demo URL:** `http://localhost:5173/` (proxies `/api` to `http://127.0.0.1:8000`)
- **FastAPI Built-In Static UI:** `http://localhost:8000/`
- **Swagger / OpenAPI Docs:** `http://localhost:8000/docs`

Key environment variables (`.env.example`):
- `CHEST_XRAY_CHECKPOINT_PATH=checkpoints/best_model.pt`
- `TORCH_DEVICE=cpu`
- `CORS_ORIGINS=http://localhost:8000,http://127.0.0.1:8000,http://localhost:5173,http://127.0.0.1:5173`
- `HF_HUB_OFFLINE=1` (after initial Hugging Face model download)

### 5. Run Complete Test Suite & Held-Out Evaluation

```bash
# Set HF_HUB_OFFLINE=1 if running offline after initial model download
python -m pytest --capture=sys -p no:faulthandler -v

# Re-run held-out CNN evaluation on the 624-image Kaggle test split
python scripts/evaluate_real_checkpoint.py --data-dir data/raw/chest_xray --verify-api
```

### Held-Out CNN Evaluation Summary (`2026-11-30`)

Evaluated `checkpoints/best_model.pt` (`chest_xray_cnn`, `224x224` RGB ImageNet normalization, `0 -> NORMAL`, `1 -> PNEUMONIA`) on the official 624-image Kaggle `test/` split (`234 NORMAL`, `390 PNEUMONIA`):
- **Accuracy:** `82.85%` | **ROC-AUC:** `0.9303` | **Pneumonia Recall:** `78.46%` | **Specificity:** `90.17%` | **Pneumonia Precision:** `93.01%` | **F1 (Binary):** `0.8512`
- **Confusion Matrix (`[[TN, FP], [FN, TP]]`):** `[[211, 23], [84, 306]]` (**84 false negatives**, **23 false positives**)
- **Limitations:** Pediatric cohort (ages 1–5) and two-class scope (`NORMAL` vs. `PNEUMONIA`) only; softmax confidence is not diagnostic certainty, and external clinical validation is still required. Full details in [docs/model_evaluation_report.md](file:///d:/project%20excel/docs/model_evaluation_report.md).

---

## Documentation Index

- [docs/architecture.md](file:///d:/project%20excel/docs/architecture.md)
- [docs/api_documentation.md](file:///d:/project%20excel/docs/api_documentation.md)
- [docs/model_evaluation_report.md](file:///d:/project%20excel/docs/model_evaluation_report.md)
- [docs/medical_rag.md](file:///d:/project%20excel/docs/medical_rag.md)
- [docs/security.md](file:///d:/project%20excel/docs/security.md)
- [docs/testing_report.md](file:///d:/project%20excel/docs/testing_report.md)
- [docs/deployment_guide.md](file:///d:/project%20excel/docs/deployment_guide.md)
- [docs/user_guide.md](file:///d:/project%20excel/docs/user_guide.md)
- [docs/medical_rag_architecture.md](file:///d:/project%20excel/docs/medical_rag_architecture.md)
- [docs/cnn_model_report.md](file:///d:/project%20excel/docs/cnn_model_report.md)
- [docs/colab_training_guide.md](file:///d:/project%20excel/docs/colab_training_guide.md)
- [docs/explainer_agent_architecture.md](file:///d:/project%20excel/docs/explainer_agent_architecture.md)
- [docs/orchestrator_architecture.md](file:///d:/project%20excel/docs/orchestrator_architecture.md)
- [docs/deployment_and_api_guide.md](file:///d:/project%20excel/docs/deployment_and_api_guide.md)
- [docs/final_presentation_outline.md](file:///d:/project%20excel/docs/final_presentation_outline.md)
