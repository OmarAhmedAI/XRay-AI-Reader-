"""
Intake Agent Module for X-ray Multi-Agent Decision-Support System.

This module provides an intelligent bilingual (Arabic/English) intake agent
that collects, validates, and structures patient information for downstream
processing by the ML prediction pipeline.

The Intake Agent does NOT diagnose diseases, interpret X-ray images,
or predict medical conditions. It collects and organizes information only.
"""

from intake_agent.schemas import (
    PatientContext,
    IntakeResult,
    IntakeStatus,
    ValidationError as IntakeValidationError,
    SafetyFlag,
    SymptomEntry,
    MedicationEntry,
)
from intake_agent.agent import IntakeAgent
from intake_agent.config import IntakeAgentConfig

__version__ = "0.1.0"
__all__ = [
    "IntakeAgent",
    "IntakeAgentConfig",
    "PatientContext",
    "IntakeResult",
    "IntakeStatus",
    "IntakeValidationError",
    "SafetyFlag",
    "SymptomEntry",
    "MedicationEntry",
]
