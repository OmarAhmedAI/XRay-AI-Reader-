# Component contracts (Member 1 ⇄ Member 2)

Source of truth: `src/xray_agent/schemas.py`. Changing anything here needs an issue labelled `contract` and sign-off from both members.

## What Member 2 delivers
Implement **either** option.

### Option A — Python backend
```python
from xray_agent.backends.base import BaseBackend, ImageInput
from xray_agent.schemas import ClassificationResult, LabelScore, Region, ShapResult

class MyBackend(BaseBackend):
    name = "my-model"
    def classify(self, image: ImageInput, modality):          # image.pil is an RGB PIL image
        return ClassificationResult(modality=modality, model_name="densenet121", model_version="1.0",
                                    scores=[LabelScore(label="Effusion", probability=0.83), ...])
    def explain(self, image: ImageInput, modality, label):
        return ShapResult(label=label, method="gradient-shap",
                          regions=[Region(bbox=(0.05, 0.60, 0.35, 0.95), shap_value=0.42)])
```
Run with `XRAY_BACKEND=python:my_pkg.my_module:MyBackend` (class needs a no-argument constructor; load weights inside `__init__`).

### Option B — precomputed JSON
`data/precomputed/<image_filename_without_extension>.json`:
```json
{
  "classification": {"modality": "chest", "model_name": "densenet121", "model_version": "1.0",
                     "scores": [{"label": "Effusion", "probability": 0.83}, {"label": "Mass", "probability": 0.07}]},
  "shap": {"Effusion": {"label": "Effusion", "method": "gradient-shap", "heatmap_path": null,
                        "regions": [{"bbox": [0.05, 0.60, 0.35, 0.95], "shap_value": 0.42}]}}
}
```

## Rules (acceptance checklist)
- [ ] **Labels**: chest = NIH names exactly (`Pleural_Thickening`, …) (+ optional `No Finding`); fracture = `fractured` / `non_fractured`.
- [ ] **Probabilities** in [0,1]: sigmoid per label for chest (multi-label); softmax for fracture.
- [ ] **Thresholds**: recommend calibrated per-label thresholds (tell M1; today one global `POSITIVE_THRESHOLD`).
- [ ] **bbox**: normalised `[x0, y0, x1, y1]`, origin top-left of the *original* image, `x0<x1`, `y0<y1`. Convert superpixels/segments to boxes.
- [ ] **shap_value** sign: `> 0` pushes towards the label, `< 0` pushes against. Same scale within one `ShapResult` (the Explainer reports relative shares).
- [ ] **Regions**: 1–10 per label, most influential first is nice but not required.
- [ ] **heatmap_path** (optional): grayscale PNG, same aspect ratio, readable from the app host.
- [ ] `classify` and `explain` are deterministic for the same image (fix seeds) and finish in a few seconds on CPU/GPU.
- [ ] **Splits**: use the official NIH `train_val_list.txt` / `test_list.txt` (patient-level). Report AUROC per label and fracture sensitivity/specificity.

## What Member 1 guarantees
`Orchestrator.run(...)` always returns a `Report` (never raises); contract violations become `status="error"` with the node name; SHAP failure degrades to a finding without localisation.
