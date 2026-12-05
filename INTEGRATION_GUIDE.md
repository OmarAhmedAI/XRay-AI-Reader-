# LangGraph Integration Guide — Citations & Response Safeguards

## Target Sequence

```
CNN Prediction + SHAP + Medical RAG Evidence
                 │
                 ▼
          Explainer Agent
                 │
                 ▼
      Citation Mapping & Validation   (citations.run_citation_node)
                 │
                 ▼
         Response Safeguards          (safeguards.run_safeguards_node)
                 │
                 ▼
           Final Response
```

## Example Integration (Peter's LangGraph Workflow)

```python
from citations import CitationNodeInput, run_citation_node
from safeguards import SafeguardsNodeInput, run_safeguards_node

# 1. Citation Mapping + Validation node
cit_out = run_citation_node(
    CitationNodeInput(
        explainer_output=explainer_output,
        rag_evidence=rag_response.evidence,
    )
)

# 2. Response Safeguards node
sg_out = run_safeguards_node(
    SafeguardsNodeInput(
        response=explainer_output,
        claims=cit_out.mapped_claims,
        evidence=cit_out.evidence,
        patient_context=patient_context,
        prediction=cnn_prediction.model_dump() if cnn_prediction else None,
        citation_results=cit_out.citation_validation,
        shap_present=bool(shap_result),
        existing_emergency_flagged=emergency_flagged,
        language=detected_language,
    )
)

if not sg_out.safeguard_result.is_valid:
    # Never return an unsafe response; surface validation_errors & safe fallback
    errors = sg_out.safeguard_result.validation_errors
```

## Required Inputs & Guarantees
- **No UI dependency:** Both `citations` and `safeguards` operate purely on Pydantic schemas and plain Python types.
- **No mutation:** `MedicalEvidence` is frozen (`ConfigDict(frozen=True)`), and original RAG evidence/URLs are preserved verbatim.
- **No PHI logging:** `validate_response()` logs only aggregate status, error counts, warning counts, and emergency booleans.
