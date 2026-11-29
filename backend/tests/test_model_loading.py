from app.inference import FracturePredictor


def test_model_loading():
    predictor = FracturePredictor(
        checkpoint_path="models/fracture/swinv2_tiny_bfmrx_best.pth",
        preprocess_config_path="models/fracture/preprocess_config.json",
        class_mapping_path="models/fracture/class_mapping.json",
        device="cpu"
    )

    assert predictor.model is not None

    assert predictor.class_to_idx == {
        "fractured": 0,
        "not fractured": 1
    }

    assert predictor.device.type == "cpu"