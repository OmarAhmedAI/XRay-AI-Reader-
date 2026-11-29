# XRay AI Reader

**AI-powered bone fracture detection from X-ray images using Deep Learning.**

## Overview

XRay AI Reader is a medical AI project that analyzes X-ray images and predicts whether a bone fracture is present.

The system uses a trained **Swin Transformer V2-Tiny** model to classify uploaded X-ray images into two categories:

- **Fractured**
- **Not Fractured**

The project combines a React frontend, a FastAPI backend, and a PyTorch deep learning model to provide an integrated image classification workflow.

> **Disclaimer:** This project is intended for educational and research purposes only. Its predictions are not medical diagnoses and must not replace professional medical evaluation.

## How It Works

1. The user uploads an X-ray image through the frontend.
2. The backend validates the uploaded image.
3. The image is preprocessed using the same transformations applied during model training.
4. The Swin Transformer model analyzes the image and generates class probabilities.
5. The API returns the predicted class, probabilities, and safety messages.
6. The frontend displays the result to the user.

## Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React, Vite |
| Backend | Python, FastAPI |
| Deep Learning | PyTorch, TorchVision, timm |
| Image Processing | Pillow, NumPy |
| Testing | Pytest, HTTPX |

## AI Model

- **Architecture:** Swin Transformer V2-Tiny
- **Input size:** 256 × 256 RGB
- **Output:** Binary classification
- **Classes:** Fractured (0), Not Fractured (1)
- **Inference device:** CPU

### Model Evaluation

The model achieved the following results on its test dataset:

| Metric | Score |
|---|---:|
| Accuracy | 92.22% |
| Precision | 86.19% |
| Recall | 98.56% |
| Specificity | 87.01% |
| F1-Score | 91.96% |
| ROC-AUC | 0.9870 |

These metrics describe performance on the evaluation dataset and do not guarantee real-world clinical accuracy.

## Project Structure

```text
XRay-AI-Reader/
├── backend/
│   ├── app/
│   │   ├── main.py
│   │   ├── inference.py
│   │   ├── validation.py
│   │   └── safety.py
│   ├── models/
│   │   └── fracture/
│   ├── tests/
│   └── requirements.txt
│
├── frontend/
│   ├── public/
│   ├── src/
│   └── package.json
│
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12+
- Node.js and npm
- Git

### 1. Clone the Repository

```bash
git clone https://github.com/OmarAhmedAI/XRay-AI-Reader-.git
cd XRay-AI-Reader-
```

### 2. Set Up the Backend

```bash
cd backend
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

### 3. Add the Model Checkpoint

The trained model checkpoint is not included in the repository because it exceeds GitHub's standard file-size limit.

Obtain `swinv2_tiny_bfmrx_best.pth` from the project team and place it in:

```text
backend/models/fracture/swinv2_tiny_bfmrx_best.pth
```

### 4. Run the Backend

From the `backend` directory:

```bash
uvicorn app.main:app --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

### 5. Run the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open the local URL displayed by Vite, usually:

`http://localhost:5173`

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API status |
| GET | `/health` | Health check |
| POST | `/validate-image` | Validate an uploaded image |
| POST | `/predict` | Classify an X-ray image |

The `/predict` endpoint accepts an image using `multipart/form-data` and returns the predicted class, fracture probability, class probabilities, and safety messages.

## Testing

Backend tests cover image validation, model loading, prediction, and API functionality.

Run the tests from the `backend` directory:

```bash
python -m pytest -v
```

**Current status:** 9 tests passing.

## Team

| Member | Responsibility |
|---|---|
| Peter Raafat | Architecture, LangGraph, UI, and integration |
| Omar Ahmed | Dataset, PyTorch model, evaluation, and SHAP |
| Omar Alropy | FastAPI, validation, prediction, and deterministic safety |
| Youssef Abo Hatab | Intake Agent, Medical RAG, citations, and response safeguards |

---

**XRay AI Reader — AI-assisted bone fracture classification from X-ray images.**