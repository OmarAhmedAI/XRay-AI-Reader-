# Testing & integration

| Level | What | Where |
|---|---|---|
| Unit | schemas, region wording, payload shares, safety rules, overlay | `tests/test_schemas.py`, `test_explainer.py`, `test_safety.py`, `test_viz.py` |
| Graph (integration) | positive / no-finding / uncertain / SHAP-failure / invalid-image / contract-violation / hallucinating-LLM / precomputed paths | `tests/test_graph.py` |
| Contract | real backend returns valid `ClassificationResult` + `ShapResult` | run `python -m xray_agent.cli <img> --modality chest` with `XRAY_BACKEND=python:...` |
| UI smoke | app renders without exceptions | `streamlit.testing.v1.AppTest` |
| Manual E2E | upload 5 chest + 5 fracture images, both languages, LLM on/off, threshold slider | checklist below |

**Integration checklist (M3):** contract check passes · every trace node `ok` or documented `fallback` · explanation never contains a percentage absent from the scores · `error` reports readable · latency per node recorded from the trace table · demo works with Internet off (template mode).
