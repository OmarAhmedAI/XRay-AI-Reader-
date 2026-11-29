from pathlib import Path

from PIL import Image

from app.inference import FracturePredictor


def test_real_prediction():
    predictor = FracturePredictor(
        checkpoint_path="models/fracture/swinv2_tiny_bfmrx_best.pth",
        preprocess_config_path="models/fracture/preprocess_config.json",
        class_mapping_path="models/fracture/class_mapping.json",
        device="cpu"
    )

    image_path = Path("tests/sample_xray.jpg")

    image = Image.open(image_path)

    result = predictor.predict(image)

    print("\nPrediction:", result["predicted_class"])
    print("Probabilities:", result["class_probabilities"])
    print("Fracture probability:", result["fracture_probability"])

    assert result["predicted_class"] in ["fractured", "not fractured"]
    assert 0 <= result["fracture_probability"] <= 1