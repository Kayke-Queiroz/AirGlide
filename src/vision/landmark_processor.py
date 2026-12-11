"""Extração, conversão relativa e normalização de landmarks da mão.

Garante compatibilidade matemática estrita com os vetores de entrada esperados
pelos modelos existentes:
- `model/keypoint_classifier`: 42 atributos float normalizados relativos ao pulso (landmark 0).
- `model/point_history_classifier`: 32 atributos float representando 16 passos temporais.
"""

from __future__ import annotations

from collections import deque
from typing import Sequence


class LandmarkProcessor:
    """Converte coordenadas de landmarks em vetores de atributos normalizados."""

    @staticmethod
    def to_pixel_coordinates(
        normalized_landmarks: Sequence[tuple[float, float]],
        image_width: int,
        image_height: int,
    ) -> list[list[int]]:
        """Converte landmarks normalizados `[0, 1]` para coordenadas em pixels.

        Args:
            normalized_landmarks: Sequência de pares `(x, y)` normalizados.
            image_width: Largura do quadro em pixels.
            image_height: Altura do quadro em pixels.

        Returns:
            Lista de 21 pares `[x_px, y_px]` limitados às dimensões da imagem.
        """
        raise NotImplementedError("Conversão de coordenadas será implementada na etapa de visão.")

    @staticmethod
    def normalize_keypoints(landmark_list: Sequence[Sequence[int]]) -> list[float]:
        """Normaliza os 21 keypoints em relação ao pulso (índice 0) no intervalo `[-1, 1]`.

        Mantém compatibilidade direta com `pre_process_landmark` do `app.py` original
        e com o modelo `KeyPointClassifier`.

        Args:
            landmark_list: Lista de 21 coordenadas `[x, y]` em pixels.

        Returns:
            Vetor unidimensional com 42 valores float normalizados.
        """
        raise NotImplementedError("Normalização de keypoints será implementada na etapa de visão.")

    @staticmethod
    def normalize_point_history(
        point_history: deque[Sequence[int]],
        image_width: int,
        image_height: int,
    ) -> list[float]:
        """Normaliza o histórico temporal da ponta do indicador em relação ao ponto inicial.

        Mantém compatibilidade direta com `pre_process_point_history` do `app.py`
        original e com o modelo `PointHistoryClassifier`.

        Args:
            point_history: Fila circular contendo o histórico de coordenadas `[x, y]`.
            image_width: Largura do quadro em pixels.
            image_height: Altura do quadro em pixels.

        Returns:
            Vetor unidimensional normalizado pelas dimensões do quadro.
        """
        raise NotImplementedError("Normalização de histórico temporal será implementada na etapa de visão.")
