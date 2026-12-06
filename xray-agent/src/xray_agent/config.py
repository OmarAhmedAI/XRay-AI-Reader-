"""Central configuration. Everything is overridable through environment variables."""
import os
from dataclasses import dataclass


@dataclass
class Settings:
    backend: str = "mock"                      # mock | precomputed | python:<module>:<Class>
    precomputed_dir: str = "data/precomputed"
    llm_model: str = "claude-sonnet-5-5"
    positive_threshold: float = 0.5            # TODO(Member 2): calibrate per label on validation data
    uncertain_margin: float = 0.10             # |p - threshold| <= margin  -> flagged "uncertain"
    max_findings: int = 2                      # how many positive labels get a SHAP explanation
    max_image_mb: float = 15.0
    min_side_px: int = 64

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            backend=os.getenv("XRAY_BACKEND", d.backend),
            precomputed_dir=os.getenv("XRAY_PRECOMPUTED_DIR", d.precomputed_dir),
            llm_model=os.getenv("LLM_MODEL", d.llm_model),
            positive_threshold=float(os.getenv("POSITIVE_THRESHOLD", d.positive_threshold)),
            uncertain_margin=float(os.getenv("UNCERTAIN_MARGIN", d.uncertain_margin)),
            max_findings=int(os.getenv("MAX_FINDINGS", d.max_findings)),
            max_image_mb=float(os.getenv("MAX_IMAGE_MB", d.max_image_mb)),
            min_side_px=int(os.getenv("MIN_SIDE_PX", d.min_side_px)),
        )
