import json
import torch
import timm
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as TF


class SquarePad:
    def __call__(self, image):
        width, height = image.size
        max_side = max(width, height)
        left = (max_side - width) // 2
        top = (max_side - height) // 2
        right = max_side - width - left
        bottom = max_side - height - top
        return TF.pad(image, [left, top, right, bottom], fill=0)


class FracturePredictor:
    def __init__(self, checkpoint_path, preprocess_config_path, class_mapping_path, device=None):
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu")
        )

        with open(preprocess_config_path, "r") as f:
            self.preprocess_config = json.load(f)

        with open(class_mapping_path, "r") as f:
            mapping = json.load(f)

        self.class_to_idx = mapping["class_to_idx"]
        self.idx_to_class = {int(k): v for k, v in mapping["idx_to_class"].items()}

        checkpoint = torch.load(checkpoint_path,map_location=self.device, weights_only=False)
        self.model = timm.create_model(
            checkpoint["model_name"],
            pretrained=False,
            num_classes=len(self.class_to_idx)
        )
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.model.to(self.device).eval()

        size = self.preprocess_config["image_size"]
        mean = self.preprocess_config["mean"]
        std = self.preprocess_config["std"]

        self.transform = transforms.Compose([
            transforms.Resize(size),
            SquarePad(),
            transforms.Resize((size, size)),
            transforms.ToTensor(),
            transforms.Normalize(mean, std)
        ])

    @torch.inference_mode()
    def predict(self, image: Image.Image):
        image = image.convert("RGB")

        tensor = self.transform(image).unsqueeze(0).to(self.device)

        logits = self.model(tensor)
        probabilities = torch.softmax(logits, dim=1)[0]

        predicted_idx = int(torch.argmax(probabilities).item())

        return {
            "predicted_class": self.idx_to_class[predicted_idx],
            "class_probabilities": {
                self.idx_to_class[i]: float(probabilities[i].item())
                for i in range(len(probabilities))
            },
            "fracture_probability": float(
                probabilities[self.class_to_idx["fractured"]].item()
            )
        }
