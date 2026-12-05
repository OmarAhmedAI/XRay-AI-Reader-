# XRay AI Reader — Unified Clinical Triage Platform

A single end-to-end AI decision-support platform connecting **Chest X-Ray (MobileNetV2)** and **Bone Fracture X-Ray (SwinV2-Tiny)** vision models, **Grad-CAM / Input-Gradient XAI**, a **Bilingual (Arabic & English) Intake Agent**, a **Medical Guidelines RAG** engine, **Deterministic Safeguards**, **LangGraph Orchestration**, **SQLite Persistence**, and a **React + Vite Dashboard**.

> **Medical Disclaimer:** For educational and preliminary triage decision-support only. Not a medical diagnosis and not a substitute for a qualified radiologist or physician.

## Architecture

1. **Bilingual Intake Agent (`backend/app/agents/intake/`)** — Language detection (`en`/`ar`/`mixed`), clinical context extraction, validation, missing-field follow-up questions, and emergency red-flag escalation.
2. **Vision Models + XAI (`backend/app/models_service/`)**:
   - **Fracture**: `SwinV2-Tiny` (`backend/models/fracture/swinv2_tiny_bfmrx_best.pth`) + Input-Gradient spatial attribution & unpadded bounding boxes.
   - **Chest**: `MobileNetV2` converted to PyTorch (`backend/models/chest/mobilenetv2_chest_best.pth` from `best_model.keras`) + Grad-CAM (`out_relu` 7×7×1280) with Youden-calibrated threshold (`0.5593`).
   - **Modality Router**: Supports `auto` (unambiguous intake context or clinical text), `chest`, or `fracture`. Auto asks the user to choose when clinical clues are absent or conflicting; it does not guess from image aspect ratio.
3. **Medical Knowledge Base & Hybrid RAG (`backend/app/rag/` + `backend/data/medical_kb/`)** — Offline-safe TF-IDF word + character n-gram retriever with Arabic-to-English clinical term expansion and frozen `MedicalEvidence` citations.
4. **Explainer Agent & Safeguards (`backend/app/agents/explainer.py`, `safeguards.py`)** — Combines model scores, XAI regions, patient context, and RAG citations in English or Arabic (optional LLM via `ANTHROPIC_API_KEY` / `OPENAI_API_KEY` / `GEMINI_API_KEY`, or deterministic bilingual template fallback). Blocks diagnostic/treatment language, unverified citations, and unsupported percentages.
5. **LangGraph Orchestrator (`backend/app/orchestrator/graph.py`)** — Executes `intake -> validate_input -> route_modality -> predict -> explain_xai -> medical_rag -> explainer -> safeguards -> compose_report` with per-node latency tracing.
6. **FastAPI + SQLite (`backend/app/main.py`, `backend/app/db.py`)** — Persists analyses and intake sessions, supports search/filtering, Markdown/JSON report export, and record deletion (Egyptian Law No. 151/2020 compliance).
7. **React + Vite Frontend (`frontend/src/`)** — Connected Dashboard, Multi-Agent New Analysis workspace, Previous Analyses history, Reports + RAG Explorer, and System/Model Settings.

## Running the Unified Platform

### Option 1: One-click launcher (Windows PowerShell)
```powershell
.\start_platform.ps1
```

### Option 2: Manual start
**Backend:**
```powershell
cd backend
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

**Frontend:**
```powershell
cd frontend
npm run dev
```

Then open `http://localhost:5173`.

## Running Tests
```powershell
cd backend
.\.venv\Scripts\python.exe -m pytest -v
```
```powershell
cd frontend
npm run lint
npm run build
```
