"""Subsistema de visão computacional (`src.vision`).

Exporta o rastreador `HandTracker`, a estrutura `HandFrameData` e o normalizador
geométrico `LandmarkNormalizer`.
"""

from src.vision.normalizer import (
    FEATURE_VECTOR_SIZE,
    NUM_HAND_LANDMARKS,
    REFERENCE_PALM_SCALE,
    HandFrameData,
    LandmarkNormalizer,
)
from src.vision.tracker import HandTracker

__all__ = [
    "FEATURE_VECTOR_SIZE",
    "NUM_HAND_LANDMARKS",
    "REFERENCE_PALM_SCALE",
    "HandFrameData",
    "HandTracker",
    "LandmarkNormalizer",
]
