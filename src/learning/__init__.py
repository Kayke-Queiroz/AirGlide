"""Subsistema de aprendizado e customização de gestos (`src.learning`).

Permite ao usuário gravar novas amostras de gestos estáticos ou dinâmicos em
tempo de execução e retreinar classificadores leves (`scikit-learn` / TFLite)
sem necessidade de abrir notebooks externos.
"""

from src.learning.dynamic_trainer import DynamicGestureTrainer
from src.learning.gesture_recorder import GestureRecorder

__all__ = ["GestureRecorder", "DynamicGestureTrainer"]
