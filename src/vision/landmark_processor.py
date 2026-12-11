"""Extração, conversão relativa e normalização de landmarks da mão.

Garante compatibilidade matemática estrita com os vetores de entrada esperados
pelos modelos existentes:
- `model/keypoint_classifier`: 42 atributos float normalizados relativos ao pulso (landmark 0).
- `model/point_history_classifier`: 32 atributos float representando 16 passos temporais.
"""

from __future__ import annotations

from collections import deque
import itertools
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
        pixel_points: list[list[int]] = []
        for norm_x, norm_y in normalized_landmarks:
            px = min(max(int(norm_x * image_width), 0), image_width - 1)
            py = min(max(int(norm_y * image_height), 0), image_height - 1)
            pixel_points.append([px, py])
        return pixel_points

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
        if not landmark_list:
            return []

        base_x, base_y = landmark_list[0][0], landmark_list[0][1]
        relative_coords: list[float] = []
        for point in landmark_list:
            relative_coords.append(float(point[0] - base_x))
            relative_coords.append(float(point[1] - base_y))

        max_value = max(map(abs, relative_coords), default=0.0)
        if max_value == 0.0:
            return [0.0 for _ in relative_coords]

        return [val / max_value for val in relative_coords]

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
        if not point_history or image_width <= 0 or image_height <= 0:
            return []

        points = [list(pt) for pt in point_history]
        base_x, base_y = points[0][0], points[0][1]

        normalized: list[list[float]] = []
        for pt in points:
            normalized.append(
                [
                    (pt[0] - base_x) / float(image_width),
                    (pt[1] - base_y) / float(image_height),
                ]
            )

        return list(itertools.chain.from_iterable(normalized))
