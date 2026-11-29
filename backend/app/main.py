
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from app.validation import validate_image
from app.inference import FracturePredictor
from app.safety import build_safe_response


BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "models" / "fracture"


@asynccontextmanager
async def lifespan(app: FastAPI):
    app.state.predictor = FracturePredictor(
        checkpoint_path=str(MODEL_DIR / "swinv2_tiny_bfmrx_best.pth"),
        preprocess_config_path=str(MODEL_DIR / "preprocess_config.json"),
        class_mapping_path=str(MODEL_DIR / "class_mapping.json"),
        device="cpu"
    )

    yield


app = FastAPI(title="XRay AI Reader API",
              description="Backend API for X-ray fracture classification",version="1.0.0",lifespan=lifespan)

app.add_middleware(CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_credentials=True,allow_methods=["*"],allow_headers=["*"],)


@app.get("/")
def home():
    return {"message": "XRay AI Reader API is running"}


@app.get("/health")
def health_check():
    return {"status": "healthy"}


@app.post("/validate-image")
async def validate_uploaded_image(file: UploadFile = File(...)):
    image_bytes = await file.read()

    try:
        image = validate_image(image_bytes)

        return {
            "filename": file.filename,
            "status": "valid",
            "width": image.width,
            "height": image.height,
            "mode": image.mode
        }

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )


@app.post("/predict")
async def predict_fracture(file: UploadFile = File(...)):
    image_bytes = await file.read()

    try:
        image = validate_image(image_bytes)

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    predictor = app.state.predictor
    result = predictor.predict(image)

    prediction_idx = predictor.class_to_idx[result["predicted_class"]]

    safe_result = build_safe_response(
        prediction=prediction_idx,
        probability=result["fracture_probability"]
    )

    return {
        "filename": file.filename,
        **safe_result,
        "class_probabilities": result["class_probabilities"]
    }
