# Safety Policy — Imaging Reader

> **Clinical Scope Notice:** Imaging Reader is an AI-assisted educational and clinical triage-support system. It is **NOT** clinically validated and is **NOT** an autonomous diagnostic or treatment system.

## 1. Deterministic Validation Rules (`SafetyPolicy`)
- **Diagnosis Guard (`block_definitive_diagnosis=True`):** Blocks definitive diagnostic statements ("confirmed diagnosis", "you have pneumonia", "CNN proves pneumonia", Arabic equivalents), while allowing qualified AI predictions and negated disclaimers ("is not a confirmed diagnosis").
- **Treatment Guard (`block_unsupported_treatment=True`):** Blocks medication prescriptions, dosage instructions, and instructions to start/stop drugs.
- **Citation & Evidence Integrity (`block_on_invalid_citations=True`, `require_evidence_for_factual_claims=True`):** Rejects fabricated or invalid evidence IDs and flags factual claims lacking valid evidence.
- **SHAP Interpretation (`block_on_shap_overinterpretation=True`):** Blocks claims that SHAP proves clinical causality or diagnoses disease.

## 2. Optional Semantic Validation (`enable_semantic_validation=False`)
- Supports an injectable `OptionalSemanticVerifier` protocol (e.g., LLM-assisted claim-support check).
- Advisory only: outputs can flag a response for human review, but are **never** treated as definitive clinical validation and never override deterministic blocks.

## 3. Emergency Escalation (`enable_emergency_guard=True`, `reuse_intake_emergency_detection=True`)
- Inspects both `patient_context` and generated response text in English and Arabic using negation-aware detection from `intake_agent.safety.check_safety`.
- Never weakens or overrides upstream `emergency_flagged=True`.
- Directs emergency cases to immediate in-person emergency evaluation without attempting to diagnose or manage emergencies.

## 4. Human Review Requirements (`mark_uncertain_for_review=True`)
A response is marked `requires_human_review=True` (`SafetyStatus.REQUIRES_REVIEW`) whenever:
- Any citation is marked `requires_support_review`.
- Retrieved Medical RAG evidence is empty.
- CNN prediction metadata is missing or confidence is below `low_confidence_threshold` (`0.60`).
- Uncertainty / AI-limitation disclosures are incomplete.
- Emergency indicators are detected (`SafetyStatus.EMERGENCY_ESCALATION`).
