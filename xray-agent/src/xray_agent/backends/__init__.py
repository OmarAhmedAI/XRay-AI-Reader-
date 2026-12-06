"""Pluggable model backends (Member 2 implements one of these)."""
from importlib import import_module

from ..config import Settings
from .base import BackendError, BaseBackend, ImageInput
from .mock import MockBackend
from .precomputed import PrecomputedBackend

__all__ = ["BaseBackend", "BackendError", "ImageInput", "MockBackend", "PrecomputedBackend", "load_backend"]


def load_backend(settings: Settings) -> BaseBackend:
    spec = settings.backend
    if spec == "mock":
        return MockBackend()
    if spec == "precomputed":
        return PrecomputedBackend(settings.precomputed_dir)
    if spec.startswith("python:"):                      # python:my_pkg.module:MyBackend
        module, _, cls = spec[len("python:"):].rpartition(":")
        return getattr(import_module(module), cls)()
    raise ValueError(f"Unknown XRAY_BACKEND '{spec}'")
