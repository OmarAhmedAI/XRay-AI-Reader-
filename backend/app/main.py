"""Unified FastAPI Gateway for XRay-AI-Reader Platform (Models + Intake + XAI + RAG + Orchestrator)."""

from __future__ import annotations

import os
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel, Field

from app.agents.intake import IntakeAgent, IntakeStatus, PatientContext
from app.db import PlatformDB
from app.models_service import ChestPredictor, FracturePredictor
from app.orchestrator import PlatformOrchestrator
from app.rag import MedicalRAGRetriever, RAGQuery
from app.safety import build_safe_response
from app.validation import validate_image

BASE_DIR = Path(__file__).resolve().parent.parent
FRACTURE_DIR = BASE_DIR / "models" / "fracture"
CHEST_DIR = BASE_DIR / "models" / "chest"
KB_DIR = BASE_DIR / "data" / "medical_kb"
DB_PATH = BASE_DIR / "data" / "platform.db"


@asynccontextmanager
async def lifespan(app: FastAPI):
    device = os.getenv("TORCH_DEVICE", "cpu")
    fracture_predictor = FracturePredictor(
        checkpoint_path=str(FRACTURE_DIR / "swinv2_tiny_bfmrx_best.pth"),
        preprocess_config_path=str(FRACTURE_DIR / "preprocess_config.json"),
        class_mapping_path=str(FRACTURE_DIR / "class_mapping.json"),
        metrics_path=str(FRACTURE_DIR / "test_metrics.json"),
        device=device,
    )
    chest_predictor = ChestPredictor(
        checkpoint_path=str(CHEST_DIR / "mobilenetv2_chest_best.pth"),
        keras_fallback_path=str(CHEST_DIR / "best_model.keras"),
        run_info_path=str(CHEST_DIR / "run_info.json"),
        device=device,
    )
    rag_retriever = MedicalRAGRetriever(KB_DIR)
    intake_agent = IntakeAgent()
    db = PlatformDB(DB_PATH)
    orchestrator = PlatformOrchestrator(
        fracture_predictor=fracture_predictor,
        chest_predictor=chest_predictor,
        rag_retriever=rag_retriever,
        intake_agent=intake_agent,
    )

    app.state.predictor = fracture_predictor
    app.state.fracture_predictor = fracture_predictor
    app.state.chest_predictor = chest_predictor
    app.state.rag_retriever = rag_retriever
    app.state.intake_agent = intake_agent
    app.state.db = db
    app.state.orchestrator = orchestrator
    yield


app = FastAPI(
    title="XRay AI Reader — Unified Clinical Triage Platform",
    description="Chest & Bone X-ray AI decision-support platform with LangGraph multi-agent orchestration, XAI, bilingual intake, and Medical RAG.",
    version="2.0.0",
    lifespan=lifespan,
)

cors_env = os.getenv("CORS_ORIGINS", "")
default_origins = [
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    "http://localhost:3000",
    "http://127.0.0.1:3000",
]
allowed_origins = [o.strip() for o in cors_env.split(",") if o.strip()] or default_origins

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IntakeMessageRequest(BaseModel):
    message: str = Field(..., min_length=1)
    session_id: Optional[str] = None
    language: Optional[str] = None
    reset: bool = False


class IntakeResetRequest(BaseModel):
    session_id: str


# ------------------------------------------------------------------ health & backward-compatible routes
@app.get("/")
def home():
    return {"message": "XRay AI Reader Unified Platform API is running", "version": "2.0.0"}


@app.get("/health")
def health_check():
    orch: PlatformOrchestrator = app.state.orchestrator
    rag: MedicalRAGRetriever = app.state.rag_retriever
    return {
        "status": "healthy",
        "models": {
            "fracture": {
                "loaded": app.state.fracture_predictor is not None,
                "architecture": app.state.fracture_predictor.model_name,
            },
            "chest": {
                "loaded": app.state.chest_predictor is not None,
                "architecture": "MobileNetV2-ChestXray",
            },
        },
        "rag_chunks_indexed": len(rag.chunks),
        "llm_enabled": orch.llm_enabled,
    }


@app.post("/validate-image")
async def validate_uploaded_image(file: UploadFile = File(...)):
    image_bytes = await file.read()
    try:
        image = validate_image(image_bytes)
        return {
            "filename": file.filename,
            "status": "valid",
            "width": image.width,
            "height": image.height,
            "mode": image.mode,
        }
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))


@app.post("/predict")
async def predict_fracture(file: UploadFile = File(...)):
    """Backward-compatible single-model fracture endpoint."""
    image_bytes = await file.read()
    try:
        image = validate_image(image_bytes)
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error))

    predictor = app.state.predictor
    result = predictor.predict(image)
    prediction_idx = predictor.class_to_idx[result["predicted_class"]]
    safe_result = build_safe_response(
        prediction=prediction_idx,
        probability=result["fracture_probability"],
    )
    return {
        "filename": file.filename,
        **safe_result,
        "class_probabilities": result["class_probabilities"],
    }


# ------------------------------------------------------------------ unified platform routes
@app.post("/api/intake/message")
def intake_message(req: IntakeMessageRequest):
    db: PlatformDB = app.state.db
    agent: IntakeAgent = app.state.intake_agent
    session_id = req.session_id or str(uuid.uuid4())

    if req.reset:
        db.delete_intake_session(session_id)
        existing_ctx, asked, messages = None, set(), []
    else:
        existing_ctx, asked, messages = db.get_intake_session(session_id)

    result = agent.process(
        user_message=req.message,
        existing_context=existing_ctx,
        language=req.language,
        asked_fields=asked,
    )

    if result.missing_fields:
        next_field = result.missing_fields[0]
        if result.follow_up_question and result.status == IntakeStatus.COLLECTING:
            asked.add(next_field)

    messages.append({"role": "user", "text": req.message})
    reply = result.follow_up_question or (
        "تم جمع المعلومات الأساسية وجاهزون لتحليل الأشعة."
        if result.patient_context.preferred_language == "ar"
        else "Essential clinical context collected. Ready for X-ray analysis."
    )
    messages.append({"role": "assistant", "text": reply})

    db.save_intake_session(session_id, result.patient_context, asked, messages)
    return {
        "session_id": session_id,
        "result": result.model_dump(mode="json"),
        "assistant_reply": reply,
        "messages": messages,
    }


@app.post("/api/intake/reset")
def intake_reset(req: IntakeResetRequest):
    app.state.db.delete_intake_session(req.session_id)
    return {"status": "reset", "session_id": req.session_id}


@app.post("/api/analyze")
async def analyze_xray(
    file: UploadFile = File(...),
    modality: str = Form("auto"),
    language: str = Form("auto"),
    clinical_text: str = Form(""),
    session_id: str = Form(""),
    threshold: Optional[float] = Form(None),
    use_llm: bool = Form(True),
):
    raw_bytes = await file.read()
    db: PlatformDB = app.state.db
    orch: PlatformOrchestrator = app.state.orchestrator

    existing_ctx: PatientContext | None = None
    if session_id:
        existing_ctx, _, _ = db.get_intake_session(session_id)

    report = orch.run(
        raw_bytes=raw_bytes,
        filename=file.filename or "upload.png",
        modality=modality,
        language=language,
        clinical_text=clinical_text,
        existing_context=existing_ctx,
        threshold=threshold,
        use_llm=use_llm,
    )

    if report.status == "error":
        raise HTTPException(status_code=400, detail=report.error or "Analysis failed.")

    saved = db.save_analysis(report)
    return saved.model_dump(mode="json")


@app.get("/api/dashboard/stats")
def dashboard_stats():
    stats = app.state.db.get_dashboard_stats()
    stats["models"] = {
        "fracture": app.state.fracture_predictor.model_name,
        "chest": "MobileNetV2-ChestXray",
    }
    stats["rag_chunks"] = len(app.state.rag_retriever.chunks)
    return stats


@app.get("/api/analyses")
def list_analyses(
    q: str = Query("", description="Search filename, class, or modality"),
    modality: str = Query("all"),
    status: str = Query("all"),
    limit: int = Query(100, ge=1, le=500),
):
    return {"items": app.state.db.list_analyses(query=q, modality=modality, status=status, limit=limit)}


@app.get("/api/analyses/{analysis_id}")
def get_analysis(analysis_id: str):
    report = app.state.db.get_analysis(analysis_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return report.model_dump(mode="json")


@app.delete("/api/analyses/{analysis_id}")
def delete_analysis(analysis_id: str):
    deleted = app.state.db.delete_analysis(analysis_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return {"deleted": True, "analysis_id": analysis_id}


@app.get("/api/analyses/{analysis_id}/report/markdown")
def export_report_markdown(analysis_id: str):
    report = app.state.db.get_analysis(analysis_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    md = report.to_markdown()
    return Response(
        content=md,
        media_type="text/markdown; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="xray-report-{analysis_id[:8]}.md"'},
    )


@app.get("/api/analyses/{analysis_id}/report/json")
def export_report_json(analysis_id: str):
    report = app.state.db.get_analysis(analysis_id)
    if report is None:
        raise HTTPException(status_code=404, detail="Analysis not found.")
    return Response(
        content=report.model_dump_json(indent=2),
        media_type="application/json; charset=utf-8",
        headers={"Content-Disposition": f'attachment; filename="xray-report-{analysis_id[:8]}.json"'},
    )


@app.post("/api/rag/query")
def query_medical_rag(req: RAGQuery):
    rag: MedicalRAGRetriever = app.state.rag_retriever
    res = rag.retrieve(query=req.query, modality=req.modality, top_k=req.top_k)
    return res.model_dump(mode="json")


@app.get("/api/models/info")
def models_info():
    fp: FracturePredictor = app.state.fracture_predictor
    cp: ChestPredictor = app.state.chest_predictor
    return {
        "fracture": {
            "model_name": fp.model_name,
            "image_size": fp.image_size,
            "default_threshold": fp.default_threshold,
            "test_metrics": fp.metrics,
            "xai_method": "Input-Gradient / Smooth Spatial Attribution",
        },
        "chest": {
            "model_name": "MobileNetV2-ChestXray",
            "image_size": cp.image_size,
            "default_threshold": cp.default_threshold,
            "run_info": cp.metrics,
            "xai_method": "Grad-CAM (final conv out_relu 7x7x1280)",
        },
        "rag": {
            "chunks_indexed": len(app.state.rag_retriever.chunks),
            "kb_sources": sorted({c.source_title for c in app.state.rag_retriever.chunks}),
        },
    }
