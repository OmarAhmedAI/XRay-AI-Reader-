from pathlib import Path

import numpy as np
import torch


FEATURE_ORDER = [
    "age",
    "sex",
    "cp",
    "trestbps",
    "chol",
    "fbs",
    "restecg",
    "thalach",
    "exang",
    "oldpeak",
    "slope",
    "ca",
    "thal",
]


class Predictor:

    def __init__(self):
        base_dir = Path(__file__).resolve().parent.parent
        model_path = base_dir / "models" / "model.pt"
        scaler_path = base_dir / "models" / "scaler.npz"

        if not model_path.exists():
            raise FileNotFoundError(
                f"Model file not found: {model_path}"
            )

        if not scaler_path.exists():
            raise FileNotFoundError(
                f"Scaler file not found: {scaler_path}"
            )

        self.device = torch.device("cpu")

        self.model = torch.jit.load( str(model_path),map_location=self.device)

        self.model.eval()

        scaler = np.load(scaler_path)

        self.mean = scaler["mean"]
        self.scale = scaler["scale"]

        if len(self.mean) != 13 or len(self.scale) != 13:
            raise ValueError( "Scaler must contain exactly 13 features")

        if not np.isfinite(self.mean).all():
            raise ValueError("Scaler mean contains invalid values")

        if not np.isfinite(self.scale).all():
            raise ValueError("Scaler scale contains invalid values")

        if (self.scale <= 0).any():
            raise ValueError("Scaler scale must be positive")

    def predict(self, patient_data: dict) -> dict:
        features = [
            patient_data[name]
            for name in FEATURE_ORDER
        ]

        input_array = np.array(features,dtype=np.float32)

        if not np.isfinite(input_array).all():
            raise ValueError("Input contains invalid values")

        # Apply the same scaling used during training
        scaled_input = (input_array - self.mean) / self.scale

        input_tensor = torch.tensor(scaled_input,dtype=torch.float32).unsqueeze(0)

        with torch.inference_mode():
            logits = self.model(input_tensor)
            if logits.numel() != 1:
                raise ValueError("Model must return exactly one logit")

            probability = torch.sigmoid(logits).item()

        prediction = int(probability >= 0.5)

        return {
            "prediction": prediction,
            "probability": probability
        }