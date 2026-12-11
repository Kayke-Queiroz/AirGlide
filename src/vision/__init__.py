"""Subsistema de visão computacional (`src.vision`).

Responsável pela captura de quadros, detecção de mãos via MediaPipe e extração,
pré-processamento e normalização geométrica dos 21 landmarks compatíveis com
os classificadores de keypoints e histórico de trajetória.
"""

from src.vision.hand_tracker import HandTracker
from src.vision.landmark_processor import LandmarkProcessor

__all__ = ["HandTracker", "LandmarkProcessor"]
