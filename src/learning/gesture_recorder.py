"""Gravador estruturado de amostras de gestos para expansão do vocabulário.

Persiste vetores normalizados de keypoints (42 features) e históricos de
trajetória (32 features) em `data/gestures/`, mantendo compatibilidade com o
esquema CSV utilizado pelos modelos base em `model/`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Sequence


class GestureRecorder:
    """Gerencia sessões de coleta e validação de amostras de novos gestos."""

    def __init__(self, dataset_dir: str | Path = "data/gestures") -> None:
        """Inicializa o gravador apontando para o diretório de datasets.

        Args:
            dataset_dir: Diretório raiz onde as amostras e rótulos serão armazenados.
        """
        self.dataset_dir = Path(dataset_dir)

    def record_static_sample(self, label: str, normalized_keypoints: Sequence[float]) -> None:
        """Registra uma amostra normalizada de gesto estático.

        Args:
            label: Identificador semântico do gesto sendo gravado.
            normalized_keypoints: Vetor de 42 coordenadas relativas normalizadas.
        """
        raise NotImplementedError("Gravação de amostras estáticas será implementada na etapa de aprendizado.")

    def record_dynamic_sample(self, label: str, normalized_history: Sequence[float]) -> None:
        """Registra uma amostra normalizada de trajetória dinâmica.

        Args:
            label: Identificador semântico do gesto dinâmico.
            normalized_history: Vetor de 32 coordenadas relativas do histórico.
        """
        raise NotImplementedError("Gravação de amostras dinâmicas será implementada na etapa de aprendizado.")
