# Final presentation outline (≈12 min + 3 min demo)

1. **Problem & motivation** – X-ray triage support; why explanations matter. *(Say it is decision support, not diagnosis.)*
2. **Data** – NIH ChestX-ray14 (multi-label, 14 findings) and Fracture Multi-Region (binary). Limitations: label noise, size.
3. **System overview** – architecture diagram; the principle "model predicts · SHAP localises · LLM phrases".
4. **Models & XAI (Member 2)** – metrics (AUROC per label, fracture sensitivity/specificity), SHAP example.
5. **Orchestration (LangGraph)** – graph, typed state, traced nodes, error routing.
6. **Explainer Agent** – payload → text; why the LLM never sees the image; template fallback.
7. **Safety** – guard rules, uncertainty flag, disclaimer, privacy.
8. **UI & live demo** – upload → modality → overlay → explanation → trace. Show a guard fallback and an error case.
9. **Testing & evaluation** – 24 automated tests; faithfulness rate; latency per node.
10. **Team process** – branches, issues, milestones, CI.
11. **Limitations & future work** – calibration, DICOM, Q&A agent, clinical validation.
12. **Q&A** – prepared answers: *Why not let the LLM read the X-ray?* (unvalidated, not reproducible) · *Is SHAP reliable?* (indicative, not ground truth; checked vs NIH boxes) · *Can it be used clinically?* (no).

**Demo script:** (1) fracture image, auto-detect off → fractured, overlay; (2) chest image, Arabic explanation; (3) corrupt file → clean error; (4) disable API key → template mode; (5) open Agent trace and point at latencies.
**Backup:** record the demo video + keep `XRAY_BACKEND=mock` ready if the model service fails (say clearly it is mock).
