"""LangGraph orchestrator.

START -> validate_input -> route_modality -> classify -+-> explain_xai -> explainer -> guard -> compose_report -> END
                                                       +-> explainer (no positive finding)
        any node error ------------------------------------------------------------> error_report -> END
"""
import functools
import io
import logging
import operator
import time
from pathlib import Path
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph
from PIL import Image

from .agents.explainer import ExplainerAgent, build_payload, template_explanation
from .backends import BaseBackend, ImageInput, load_backend
from .config import Settings
from .llm import get_llm
from .safety import DISCLAIMERS, check_text
from .schemas import NEGATIVE_LABELS, ClassificationResult, Finding, Report, ShapResult, TraceEvent

log = logging.getLogger("xray_agent")


class PipelineState(TypedDict, total=False):
    raw_bytes: bytes
    filename: str
    modality_request: str
    language: str
    image_input: Any
    modality: str
    classification: ClassificationResult
    findings: list
    uncertain: bool
    payload: dict
    explanation: str
    explanation_source: str
    fallback_used: bool
    error: str
    report: Report
    trace: Annotated[list, operator.add]


def traced(name: str):
    """Times a node, records a TraceEvent and converts exceptions into a pipeline error (never crashes the UI)."""
    def deco(fn):
        @functools.wraps(fn)
        def wrapper(self, state):
            t0 = time.perf_counter()
            try:
                out = fn(self, state) or {}
            except Exception as exc:  # noqa: BLE001
                ms = (time.perf_counter() - t0) * 1000
                log.error("node %s failed: %s", name, type(exc).__name__)
                return {"error": f"{name}: {exc}", "trace": [TraceEvent(node=name, status="error", ms=ms,
                                                                        detail=type(exc).__name__)]}
            status, detail = out.pop("_status", ("ok", ""))
            out["trace"] = [TraceEvent(node=name, status=status, ms=(time.perf_counter() - t0) * 1000, detail=detail)]
            return out
        return wrapper
    return deco


class Orchestrator:
    """Facade: Orchestrator(...).run(image_bytes) -> Report. Used by the Streamlit app, the CLI and the tests."""

    def __init__(self, settings: Settings | None = None, backend: BaseBackend | None = None, llm=None,
                 use_llm: bool = True):
        self.settings = settings or Settings.from_env()
        self.backend = backend or load_backend(self.settings)
        if llm is None and use_llm:
            llm = get_llm(self.settings)
        self.explainer = ExplainerAgent(llm)
        self.graph = self._build()

    @property
    def llm_enabled(self) -> bool:
        return self.explainer.llm is not None

    # ------------------------------------------------------------------ graph
    def _build(self):
        g = StateGraph(PipelineState)
        nodes = {"validate_input": self._validate, "route_modality": self._route, "classify": self._classify,
                 "explain_xai": self._explain_xai, "explainer": self._explain, "guard": self._guard,
                 "compose_report": self._compose, "error_report": self._error_report}
        for name, fn in nodes.items():
            g.add_node(name, fn)

        def after(nxt):
            return lambda s: "error_report" if s.get("error") else nxt

        g.add_edge(START, "validate_input")
        g.add_conditional_edges("validate_input", after("route_modality"),
                                {"route_modality": "route_modality", "error_report": "error_report"})
        g.add_conditional_edges("route_modality", after("classify"),
                                {"classify": "classify", "error_report": "error_report"})
        g.add_conditional_edges(
            "classify",
            lambda s: "error_report" if s.get("error") else ("explain_xai" if s["findings"] else "explainer"),
            {"explain_xai": "explain_xai", "explainer": "explainer", "error_report": "error_report"})
        g.add_edge("explain_xai", "explainer")
        g.add_edge("explainer", "guard")
        g.add_edge("guard", "compose_report")
        g.add_edge("compose_report", END)
        g.add_edge("error_report", END)
        return g.compile()

    # ------------------------------------------------------------------ nodes
    @traced("validate_input")
    def _validate(self, state):
        raw = state["raw_bytes"]
        if len(raw) > self.settings.max_image_mb * 1024 * 1024:
            raise ValueError(f"image larger than {self.settings.max_image_mb:g} MB")
        try:
            pil = Image.open(io.BytesIO(raw))
            pil.load()
        except Exception as exc:  # noqa: BLE001
            raise ValueError("not a readable image (PNG/JPEG expected)") from exc
        if min(pil.size) < self.settings.min_side_px:
            raise ValueError(f"image too small (min side {self.settings.min_side_px}px)")
        stem = Path(state.get("filename") or "upload").stem
        return {"image_input": ImageInput(pil=pil.convert("RGB"), image_id=stem, raw_bytes=raw)}

    @traced("route_modality")
    def _route(self, state):
        req = state.get("modality_request", "auto")
        if req in ("chest", "fracture"):
            return {"modality": req}
        try:
            return {"modality": self.backend.detect_modality(state["image_input"])}
        except NotImplementedError as exc:
            raise ValueError("automatic modality detection is not supported by this backend; choose it manually") from exc

    @traced("classify")
    def _classify(self, state):
        modality = state["modality"]
        res = ClassificationResult.model_validate(self.backend.classify(state["image_input"], modality))
        if res.modality != modality:
            raise ValueError(f"backend returned modality '{res.modality}' but '{modality}' was requested")
        th, margin = self.settings.positive_threshold, self.settings.uncertain_margin
        ranked = sorted(res.scores, key=lambda s: -s.probability)
        candidates = [s for s in ranked if s.label not in NEGATIVE_LABELS][:3]
        positives = [s for s in candidates if s.probability >= th][: self.settings.max_findings]
        uncertain = any(abs(s.probability - th) <= margin for s in candidates)
        findings = [Finding(label=s.label, probability=s.probability) for s in positives]
        return {"classification": res, "findings": findings, "uncertain": uncertain}

    @traced("explain_xai")
    def _explain_xai(self, state):
        findings, failed = [], []
        for f in state["findings"]:
            try:
                shap = ShapResult.model_validate(
                    self.backend.explain(state["image_input"], state["modality"], f.label))
                findings.append(f.model_copy(update={"shap": shap}))
            except Exception as exc:  # noqa: BLE001  -> degrade gracefully, keep the finding
                log.warning("SHAP unavailable for a finding: %s", type(exc).__name__)
                failed.append(f.label)
                findings.append(f)
        out = {"findings": findings}
        if failed:
            out["_status"] = ("fallback", f"no SHAP for: {', '.join(failed)}")
        return out

    @traced("explainer")
    def _explain(self, state):
        payload = build_payload(state["findings"], sorted(state["classification"].scores, key=lambda s: -s.probability),
                                state["uncertain"], state["modality"], state.get("language", "en"))
        text, source = self.explainer.run(payload)
        return {"payload": payload, "explanation": text, "explanation_source": source}

    @traced("guard")
    def _guard(self, state):
        ok, reasons = check_text(state["explanation"], state["payload"])
        if ok:
            return {"fallback_used": False}
        log.warning("guard rejected explanation: %s", reasons)
        return {"explanation": template_explanation(state["payload"]), "explanation_source": "template",
                "fallback_used": True, "_status": ("fallback", ",".join(reasons))}

    @traced("compose_report")
    def _compose(self, state):
        lang = state.get("language", "en")
        top = sorted(state["classification"].scores, key=lambda s: -s.probability)[:8]
        report = Report(status="ok" if state["findings"] else "no_finding", modality=state["modality"], language=lang,
                        findings=state["findings"], top_scores=top, uncertain=state["uncertain"],
                        explanation=state["explanation"], explanation_source=state["explanation_source"],
                        fallback_used=state.get("fallback_used", False), disclaimer=DISCLAIMERS[lang])
        return {"report": report}

    def _error_report(self, state):
        lang = state.get("language", "en")
        report = Report(status="error", modality=state.get("modality"), language=lang, error=state.get("error"),
                        disclaimer=DISCLAIMERS[lang])
        return {"report": report}

    # ------------------------------------------------------------------ public API
    def run(self, raw_bytes: bytes, filename: str = "upload", modality: str = "auto", language: str = "en") -> Report:
        language = language if language in DISCLAIMERS else "en"
        out = self.graph.invoke({"raw_bytes": raw_bytes, "filename": filename, "modality_request": modality,
                                 "language": language, "findings": [], "trace": []})
        return out["report"].model_copy(update={"trace": out["trace"]})
