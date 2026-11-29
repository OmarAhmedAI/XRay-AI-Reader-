from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request

from app.schemas import PatientInput
from app.predictor import Predictor
from app.safety import build_safe_response


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load the prediction model when the application starts
    try:
        app.state.predictor = Predictor()
        print("Prediction model loaded successfully.")

    except Exception as error:
        app.state.predictor = None
        print(f"Model loading failed: {error}")

    yield

    # Release application resources when it shuts down
    app.state.predictor = None
    print("Application shutdown completed.")


app = FastAPI(title="Heart Disease Risk Assistant API",
              description="API for heart disease risk prediction",version="1.0.0",lifespan=lifespan)


@app.get("/")
def home():
    return {"message": "Heart Disease Risk Assistant API is running"}


@app.get("/health")
def health_check(request: Request):
    return {
        "status": "healthy",
        "model_loaded": request.app.state.predictor is not None
    }


@app.post("/predict")
def predict(patient: PatientInput, request: Request):

    predictor = request.app.state.predictor

    if predictor is None:
        raise HTTPException(
            status_code=503,
            detail="Prediction model is not available"
        )

    try:
        patient_data = patient.model_dump()
        result = predictor.predict(patient_data)
        response = build_safe_response(
            prediction=result["prediction"],
            probability=result["probability"]
        )
        return response

    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail=str(error)
        )

    except Exception:
        raise HTTPException(
            status_code=500,
            detail="An internal prediction error occurred"
        )