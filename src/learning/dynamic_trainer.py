"""Treinador dinâmico de classificadores de gestos customizados.

Responsável por ajustar modelos supervisionados rápidos (via `scikit-learn`)
em segundo plano a partir das amostras combinadas dos modelos originais (`model/`)
e das gravações personalizadas do usuário (`data/gestures/`).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any


class DynamicGestureTrainer:
    """Pipeline de treinamento incremental e validação de gestos do usuário."""

    def __init__(
        self,
        dataset_dir: str | Path = "data/gestures",
        legacy_model_dir: str | Path = "model",
    ) -> None:
        """Configura os diretórios de dados customizados e modelos base.

        Args:
            dataset_dir: Diretório contendo os datasets gravados pelo usuário.
            legacy_model_dir: Diretório dos datasets e modelos TFLite originais.
        """
        self.dataset_dir = Path(dataset_dir)
        self.legacy_model_dir = Path(legacy_model_dir)

    def train_classifier(self, gesture_type: str = "static") -> dict[str, Any]:
        """Executa o treinamento rápido do classificador e retorna métricas de validação.

        Args:
            gesture_type: Tipo do modelo a treinar (`'static'` ou `'dynamic'`).

        Returns:
            Dicionário contendo acurácia estimada, classes ativas e caminho do artefato salvo.
        """
        raise NotImplementedError("Treinamento dinâmico será implementado na etapa de aprendizado.")
