from abc import ABC, abstractmethod
from dataclasses import dataclass

from PIL import Image

from ..schemas import ClassificationResult, Modality, ShapResult


class BackendError(RuntimeError):
    """Raised by a backend when it cannot serve a request."""


@dataclass
class ImageInput:
    pil: Image.Image          # RGB image
    image_id: str             # filename stem (used by the precomputed backend)
    raw_bytes: bytes


class BaseBackend(ABC):
    """Interface Member 2 implements. Orchestrator code depends ONLY on this."""
    name = "base"

    def detect_modality(self, image: ImageInput) -> Modality:
        raise NotImplementedError("This backend cannot detect the modality automatically.")

    @abstractmethod
    def classify(self, image: ImageInput, modality: Modality) -> ClassificationResult: ...

    @abstractmethod
    def explain(self, image: ImageInput, modality: Modality, label: str) -> ShapResult:
        """SHAP attribution for ONE label (regions in normalised coordinates)."""
