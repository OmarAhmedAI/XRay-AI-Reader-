---
title: Visual Explainability (Grad-CAM & SHAP) in Medical Imaging AI
organization: FDA Good Machine Learning Practice & Academic XAI Reference
modality: general
url: https://www.fda.gov/medical-devices/software-medical-device-samd/good-machine-learning-practice-medical-device-development-guiding-principles
tags: shap, grad-cam, heatmap, xai, explainability, bounding box, uncertainty, decision support
---

## How Attribution Heatmaps Work
Spatial attribution methods such as Grad-CAM (Gradient-weighted Class Activation Mapping) and Input-Gradient / SHAP compute how strongly pixels or image regions pushed the neural network score toward or away from a predicted label. Warm red regions indicate features that increased the model score, while cool blue regions indicate features that weighed against it.

## Important Interpretation Caveats
Saliency heatmaps highlight what influenced the statistical model, not confirmed anatomical pathology. High-attribution boxes may occasionally overlap image borders, markers, medical devices, or adjacent ribs rather than the true lesion. Consequently, heatmaps are meant to help reviewers audit model focus and detect potential shortcut artifacts—never to localize disease autonomously.
