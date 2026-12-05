"""Unified LangGraph Multi-Agent Orchestrator package."""

from .schemas import AnalysisReport, CitationClaim, Finding, LabelScore, Region, ShapResult, TraceEvent

__all__ = [
    "AnalysisReport",
    "CitationClaim",
    "Finding",
    "LabelScore",
    "PlatformOrchestrator",
    "Region",
    "ShapResult",
    "TraceEvent",
]


def __getattr__(name: str):
    if name == "PlatformOrchestrator":
        from .graph import PlatformOrchestrator

        return PlatformOrchestrator
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
