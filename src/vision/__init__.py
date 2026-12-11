"""Subsistema de visão computacional (`src.vision`).

Responsável pela captura de quadros, detecção de mãos via MediaPipe e extração,
pré-processamento e normalização geométrica dos 21 landmarks compatíveis com
os classificadores de keypoints e histórico de trajetória.
"""

from src.vision.hand_tracker import (
    HandDetectionResult,
    HandTracker,
    ensure_mediapipe_windows_short_path,
)
from src.vision.landmark_processor import LandmarkProcessor

__all__ = [
    "HandDetectionResult",
    "HandTracker",
    "LandmarkProcessor",
    "ensure_mediapipe_windows_short_path",
]
