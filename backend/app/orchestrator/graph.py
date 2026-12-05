"""LangGraph Multi-Agent Orchestrator connecting Intake, Models, XAI, Medical RAG, Explainer, and Safeguards."""

from __future__ import annotations

import functools
import io
import logging
import operator
import time
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from PIL import Image

from app.agents.explainer import ExplainerAgent, build_payload, template_explanation
from app.agents.intake import IntakeAgent, PatientContext, SafetyFlagLevel
from app.agents.intake.language_detector import detect_language, response_language
from app.agents.safeguards import DISCLAIMERS, SAFETY_MESSAGES, validate_and_guard_response
from app.models_service import ChestPredictor, FracturePredictor, detect_modality
from app.orchestrator.llm import get_llm_client
from app.orchestrator.schemas import (
    NEGATIVE_LABELS,
    AnalysisReport,
    Finding,
    LabelScore,
    Region,
    ShapResult,
    TraceEvent,
)
from app.orchestrator.viz import image_to_base64_png, render_overlay_image
from app.rag import MedicalRAGRetriever
from app.validation import validate_image

log = logging.getLogger(__name__)


class PipelineState(TypedDict, total=False):
    raw_bytes: bytes
    filename: str
    modality_request: str
    language_request: str
    clinical_text: str
    existing_context: PatientContext | None
    threshold_override: float | None
    use_llm: bool

    image: Image.Image
    original_b64: str
    patient_context: PatientContext | None
    safety_flags: list
    emergency_flagged: bool
    language: str
    modality: str
    modality_source: str

    model_name: str
    threshold: float
    predicted_class: str
    positive_probability: float
    scores: list[LabelScore]
    findings: list[Finding]
    uncertain: bool

    overlay_b64: str
    rag_evidence: list
    payload: dict
    explanation: str
    explanation_source: str
    fallback_used: bool
    citations: list
    safeguard_warnings: list[str]

    error: str
    report: AnalysisReport
    trace: Annotated[list[TraceEvent], operator.add]


def traced(node_name: str):
    """Wrap a graph node to measure execution latency and convert unexpected errors cleanly."""

    def decorator(fn):
        @functools.wraps(fn)
        def wrapper(self, state: PipelineState):
            t0 = time.perf_counter()
            try:
                out = fn(self, state) or {}
            except Exception as exc:  # noqa: BLE001
                ms = round((time.perf_counter() - t0) * 1000, 2)
                log.error("Node %s failed: %s", node_name, exc)
                return {
                    "error": f"{node_name}: {exc}",
                    "trace": [TraceEvent(node=node_name, status="error", ms=ms, detail=type(exc).__name__)],
                }
            status, detail = out.pop("_status", ("ok", ""))
            ms = round((time.perf_counter() - t0) * 1000, 2)
            out["trace"] = [TraceEvent(node=node_name, status=status, ms=ms, detail=detail)]
            return out

        return wrapper

    return decorator


class PlatformOrchestrator:
    """End-to-end LangGraph orchestrator combining all project modules."""

    def __init__(
        self,
        fracture_predictor: FracturePredictor,
        chest_predictor: ChestPredictor,
        rag_retriever: MedicalRAGRetriever,
        intake_agent: IntakeAgent | None = None,
        uncertain_margin: float = 0.10,
    ) -> None:
        self.fracture_predictor = fracture_predictor
        self.chest_predictor = chest_predictor
        self.rag_retriever = rag_retriever
        self.intake_agent = intake_agent or IntakeAgent()
        self.llm_client = get_llm_client()
        self.explainer = ExplainerAgent(self.llm_client)
        self.uncertain_margin = uncertain_margin
        self.graph = self._build_graph()

    @property
    def llm_enabled(self) -> bool:
        return self.llm_client is not None

    def _build_graph(self):
        g = StateGraph(PipelineState)
        nodes = {
            "intake": self._node_intake,
            "validate_input": self._node_validate_input,
            "route_modality": self._node_route_modality,
            "predict": self._node_predict,
            "explain_xai": self._node_explain_xai,
            "medical_rag": self._node_medical_rag,
            "explainer": self._node_explainer,
            "safeguards": self._node_safeguards,
            "compose_report": self._node_compose_report,
            "error_report": self._node_error_report,
        }
        for name, fn in nodes.items():
            g.add_node(name, fn)

        def next_or_error(nxt: str):
            return lambda s: "error_report" if s.get("error") else nxt

        g.add_edge(START, "intake")
        g.add_conditional_edges("intake", next_or_error("validate_input"))
        g.add_conditional_edges("validate_input", next_or_error("route_modality"))
        g.add_conditional_edges("route_modality", next_or_error("predict"))
        g.add_conditional_edges(
            "predict",
            lambda s: "error_report" if s.get("error") else ("explain_xai" if s.get("findings") else "medical_rag"),
        )
        g.add_edge("explain_xai", "medical_rag")
        g.add_edge("medical_rag", "explainer")
        g.add_edge("explainer", "safeguards")
        g.add_edge("safeguards", "compose_report")
        g.add_edge("compose_report", END)
        g.add_edge("error_report", END)
        return g.compile()

    # ------------------------------------------------------------------ nodes
    @traced("intake")
    def _node_intake(self, state: PipelineState):
        clinical_text = (state.get("clinical_text") or "").strip()
        existing = state.get("existing_context")
        lang_req = (state.get("language_request") or "auto").lower()

        if clinical_text:
            res = self.intake_agent.process(clinical_text, existing_context=existing)
            ctx = res.patient_context
            flags = res.safety_flags
            emergency = any(f.level == SafetyFlagLevel.URGENT for f in flags)
            if lang_req in ("en", "ar"):
                lang = lang_req
            else:
                lang = response_language(res.detected_language)
            detail = f"lang={lang}, symptoms={len(ctx.symptoms)}, emergency={emergency}"
            return {
                "patient_context": ctx,
                "safety_flags": flags,
                "emergency_flagged": emergency,
                "language": lang,
                "_status": ("ok", detail),
            }

        lang = lang_req if lang_req in ("en", "ar") else "en"
        if existing is not None and lang_req == "auto" and existing.preferred_language in ("en", "ar"):
            lang = existing.preferred_language
        return {
            "patient_context": existing,
            "safety_flags": [],
            "emergency_flagged": False,
            "language": lang,
            "_status": ("ok", "no_text_context"),
        }

    @traced("validate_input")
    def _node_validate_input(self, state: PipelineState):
        raw = state.get("raw_bytes", b"")
        image = validate_image(raw)  # strips EXIF/metadata and converts to RGB
        if min(image.size) < 64:
            raise ValueError("Image resolution too small (minimum side 64px).")
        return {
            "image": image,
            "original_b64": image_to_base64_png(image, max_side=720),
            "_status": ("ok", f"{image.width}x{image.height}"),
        }

    @traced("route_modality")
    def _node_route_modality(self, state: PipelineState):
        req = (state.get("modality_request") or "auto").lower().strip()
        if req in ("chest", "fracture"):
            return {"modality": req, "modality_source": "manual", "_status": ("ok", f"manual:{req}")}
        mod, source = detect_modality(
            patient_context=state.get("patient_context"),
            clinical_text=state.get("clinical_text", ""),
        )
        return {"modality": mod, "modality_source": source, "_status": ("ok", f"{source}:{mod}")}

    @traced("predict")
    def _node_predict(self, state: PipelineState):
        modality = state["modality"]
        image = state["image"]
        th_override = state.get("threshold_override")

        if modality == "chest":
            raw_res = self.chest_predictor.predict(image, threshold=th_override)
            th = float(raw_res["threshold"])
            pos_prob = float(raw_res["pneumonia_probability"])
            scores = [LabelScore(**s) for s in raw_res["scores"]]
            findings = (
                [Finding(label="Pneumonia", probability=pos_prob)]
                if pos_prob >= th
                else []
            )
            uncertain = abs(pos_prob - th) <= self.uncertain_margin
            return {
                "model_name": raw_res["model_name"],
                "threshold": th,
                "predicted_class": raw_res["predicted_class"],
                "positive_probability": pos_prob,
                "scores": sorted(scores, key=lambda s: -s.probability),
                "findings": findings,
                "uncertain": uncertain,
                "_status": ("ok", f"{raw_res['predicted_class']} ({pos_prob:.2%})"),
            }

        # Fracture modality
        raw_res = self.fracture_predictor.predict(image)
        th = float(th_override if th_override is not None else self.fracture_predictor.default_threshold)
        pos_prob = float(raw_res["fracture_probability"])
        scores = [LabelScore(**s) for s in raw_res["scores"]]
        pred_cls = "fractured" if pos_prob >= th else "not fractured"
        findings = [Finding(label="fractured", probability=pos_prob)] if pos_prob >= th else []
        uncertain = abs(pos_prob - th) <= self.uncertain_margin
        return {
            "model_name": raw_res["model_name"],
            "threshold": th,
            "predicted_class": pred_cls,
            "positive_probability": pos_prob,
            "scores": sorted(scores, key=lambda s: -s.probability),
            "findings": findings,
            "uncertain": uncertain,
            "_status": ("ok", f"{pred_cls} ({pos_prob:.2%})"),
        }

    @traced("explain_xai")
    def _node_explain_xai(self, state: PipelineState):
        modality = state["modality"]
        image = state["image"]
        updated_findings: list[Finding] = []
        overlay_b64: str | None = None
        failed: list[str] = []

        for f in state.get("findings", []):
            try:
                if modality == "chest":
                    exp = self.chest_predictor.explain(image, f.label)
                else:
                    exp = self.fracture_predictor.explain(image, f.label)

                regions = [Region(bbox=tuple(r["bbox"]), shap_value=float(r["shap_value"])) for r in exp["regions"]]
                ov_img = render_overlay_image(image, exp.get("heatmap"), regions)
                ov_b64 = image_to_base64_png(ov_img, max_side=720)
                if overlay_b64 is None:
                    overlay_b64 = ov_b64
                shap_res = ShapResult(
                    label=f.label,
                    regions=regions,
                    heatmap_base64=ov_b64,
                    method=exp["method"],
                )
                updated_findings.append(f.model_copy(update={"shap": shap_res}))
            except Exception as exc:  # noqa: BLE001
                log.warning("XAI failed for %s: %s", f.label, exc)
                failed.append(f.label)
                updated_findings.append(f)

        out: dict[str, Any] = {"findings": updated_findings}
        if overlay_b64:
            out["overlay_b64"] = overlay_b64
        if failed:
            out["_status"] = ("fallback", f"no XAI for {','.join(failed)}")
        else:
            out["_status"] = ("ok", f"{modality} heatmap")
        return out

    @traced("medical_rag")
    def _node_medical_rag(self, state: PipelineState):
        modality = state["modality"]
        pred_cls = state.get("predicted_class", "")
        ctx = state.get("patient_context")
        symptoms_str = " ".join(s.name for s in ctx.symptoms) if ctx and ctx.symptoms else ""
        uncertain_str = "uncertain threshold borderline" if state.get("uncertain") else ""
        query = f"{modality} xray {pred_cls} {symptoms_str} {uncertain_str} explainability heatmap"
        rag_res = self.rag_retriever.retrieve(query=query, modality=modality, top_k=3)
        return {
            "rag_evidence": rag_res.evidence,
            "_status": ("ok", f"{len(rag_res.evidence)} evidence chunks"),
        }

    @traced("explainer")
    def _node_explainer(self, state: PipelineState):
        payload = build_payload(
            findings=state.get("findings", []),
            top_scores=state.get("scores", []),
            uncertain=bool(state.get("uncertain", False)),
            modality=state["modality"],
            language=state.get("language", "en"),
            patient_context=state.get("patient_context"),
            rag_evidence=state.get("rag_evidence", []),
        )
        explainer = self.explainer if state.get("use_llm", True) else ExplainerAgent(None)
        text, source = explainer.run(payload)
        return {
            "payload": payload,
            "explanation": text,
            "explanation_source": source,
            "_status": ("ok", f"source={source}"),
        }

    @traced("safeguards")
    def _node_safeguards(self, state: PipelineState):
        payload = state["payload"]
        rag_evidence = state.get("rag_evidence", [])
        sg = validate_and_guard_response(state.get("explanation", ""), payload, rag_evidence)
        if sg.is_valid:
            return {
                "fallback_used": False,
                "citations": sg.citations,
                "safeguard_warnings": sg.warnings,
                "_status": ("ok", "verified"),
            }
        # Replace unsafe/hallucinated output with deterministic template
        safe_text = template_explanation(payload)
        sg2 = validate_and_guard_response(safe_text, payload, rag_evidence)
        return {
            "explanation": safe_text,
            "explanation_source": "template",
            "fallback_used": True,
            "citations": sg2.citations,
            "safeguard_warnings": sg.validation_errors + sg2.warnings,
            "_status": ("fallback", ",".join(sg.validation_errors)),
        }

    @traced("compose_report")
    def _node_compose_report(self, state: PipelineState):
        lang = state.get("language", "en")
        lang_key = "ar" if lang == "ar" else "en"
        report = AnalysisReport(
            filename=state.get("filename", "upload.png"),
            status="ok" if state.get("findings") else "no_finding",
            modality=state.get("modality"),
            modality_source=state.get("modality_source", "manual"),
            model_name=state.get("model_name", ""),
            threshold=float(state.get("threshold", 0.5)),
            language=lang_key,
            predicted_class=state.get("predicted_class"),
            positive_probability=float(state.get("positive_probability", 0.0)),
            findings=state.get("findings", []),
            top_scores=state.get("scores", []),
            uncertain=bool(state.get("uncertain", False)),
            overlay_image_base64=state.get("overlay_b64"),
            original_image_base64=state.get("original_b64"),
            patient_context=state.get("patient_context"),
            safety_flags=state.get("safety_flags", []),
            emergency_flagged=bool(state.get("emergency_flagged", False)),
            rag_evidence=state.get("rag_evidence", []),
            citations=state.get("citations", []),
            explanation=state.get("explanation", ""),
            explanation_source=state.get("explanation_source", "template"),
            fallback_used=bool(state.get("fallback_used", False)),
            safeguard_warnings=state.get("safeguard_warnings", []),
            disclaimer=DISCLAIMERS[lang_key],
            safety_message=SAFETY_MESSAGES[lang_key],
        )
        return {"report": report, "_status": ("ok", report.status)}

    def _node_error_report(self, state: PipelineState):
        lang = state.get("language", "en")
        lang_key = "ar" if lang == "ar" else "en"
        report = AnalysisReport(
            filename=state.get("filename", "upload.png"),
            status="error",
            modality=state.get("modality"),
            language=lang_key,
            error=state.get("error"),
            disclaimer=DISCLAIMERS[lang_key],
            safety_message=SAFETY_MESSAGES[lang_key],
        )
        return {"report": report}

    # ------------------------------------------------------------------ public API
    def run(
        self,
        raw_bytes: bytes,
        filename: str = "upload.png",
        modality: str = "auto",
        language: str = "auto",
        clinical_text: str = "",
        existing_context: PatientContext | None = None,
        threshold: float | None = None,
        use_llm: bool = True,
    ) -> AnalysisReport:
        out = self.graph.invoke(
            {
                "raw_bytes": raw_bytes,
                "filename": filename,
                "modality_request": modality,
                "language_request": language,
                "clinical_text": clinical_text,
                "existing_context": existing_context,
                "threshold_override": threshold,
                "use_llm": use_llm,
                "findings": [],
                "trace": [],
            }
        )
        return out["report"].model_copy(update={"trace": out["trace"]})
