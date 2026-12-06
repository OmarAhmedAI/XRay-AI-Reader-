# Architecture

![architecture](architecture.svg)

## 1. Components and owners
| Component | Owner | Responsibility |
|---|---|---|
| Streamlit UI | M1 | upload, settings, SHAP overlay, scores, explanation, trace, download |
| LangGraph orchestrator | M1 | validation, routing, calling backend, error handling, report assembly |
| Explainer Agent | M1 | builds a structured payload from classifier + SHAP, asks the LLM (or template) to phrase it |
| Safety guard | M1 | blocks diagnosis/treatment language and unsupported numbers; always adds the disclaimer |
| Model backend | M2 | `classify()` and `explain()` (SHAP) behind `BaseBackend` |
| LLM | external | optional text generation from the payload only |

## 2. Graph
```mermaid
flowchart LR
  S([START]) --> V[validate_input] --> R[route_modality] --> C[classify]
  C -- findings >= threshold --> X[explain_xai] --> E[explainer]
  C -- no finding --> E
  E --> G[guard] --> P[compose_report] --> F([END])
  V -. error .-> ER[error_report]
  R -. error .-> ER
  C -. error .-> ER --> F
```
State is a typed dict; every node is wrapped by `@traced`, which records a `TraceEvent` (node, status ok/fallback/error, ms) and converts exceptions into an `error` field. The UI therefore never sees a stack trace and always receives a `Report`.

## 3. Sequence (positive finding)
1. UI → `Orchestrator.run(bytes, filename, modality, language)`.
2. `validate_input` decodes the image; `route_modality` uses the user's choice or `backend.detect_modality()`.
3. `classify` → `ClassificationResult`; labels in `NEGATIVE_LABELS` are never findings; top `MAX_FINDINGS` positives are kept; scores near the threshold set `uncertain`.
4. `explain_xai` → one `ShapResult` per finding (failure ⇒ finding kept, status `fallback`).
5. `explainer` → deterministic payload (location words from bbox, SHAP share %, direction) → LLM or template.
6. `guard` → forbidden-term + numeric-faithfulness check; on failure replace with the template (status `fallback`).
7. `compose_report` → `Report` (+ disclaimer, + trace) → UI.

## 4. Design decisions
| Decision | Reason |
|---|---|
| Backend behind `BaseBackend` (+ mock) | Member 2 and Member 1 work in parallel; swapping real/mock is one env var |
| Pydantic contracts at every boundary | contract violations fail loudly in `classify`/`explain_xai`, not silently in the UI |
| LLM sees payload only | no image, no user text ⇒ no prompt-injection surface, cannot invent findings |
| Deterministic guard + template fallback | safety does not depend on LLM behaviour; app works offline |
| Location words computed in code | the LLM never guesses anatomy; left/right are image-relative |
| In-process orchestrator (no REST) | simplest for a student project; `Orchestrator` can be wrapped by FastAPI later without changes |

## 5. Extension points
Follow-up Q&A agent over the stored `Report` · DICOM input · Grad-CAM as an alternative XAI source · FastAPI service split · per-label calibrated thresholds · guideline RAG.

## 6. Risks
Label noise (NIH) · dataset shift · SHAP instability across runs · LLM drift (mitigated by guard) · demo-day network failure (template mode + recorded demo).
