"""Extração geométrica, normalização por escala da palma e geração de features.

Transforma os 21 landmarks brutos do MediaPipe Hands na estrutura imutável
`HandFrameData`, fornecendo:
- Landmarks normalizados `(x, y, z)` no espaço da imagem espelhada;
- Landmarks discretizados em coordenadas de pixel `(x_px, y_px)`;
- Escala anatômica da palma (distância euclidiana entre o pulso `0` e a base
  do dedo médio `9`) e distâncias entre keypoints normalizadas por essa escala;
- Vetor invariante a translação e escala com 63 features `(21 * 3)` pronto para
  classificadores de gestos customizados.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

# Índices anatômicos padrão do MediaPipe Hands
WRIST = 0
THUMB_CMC = 1
THUMB_MCP = 2
THUMB_IP = 3
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_PIP = 6
INDEX_DIP = 7
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_PIP = 10
MIDDLE_DIP = 11
MIDDLE_TIP = 12
RING_MCP = 13
RING_PIP = 14
RING_DIP = 15
RING_TIP = 16
PINKY_MCP = 17
PINKY_PIP = 18
PINKY_DIP = 19
PINKY_TIP = 20

NUM_HAND_LANDMARKS = 21
FEATURE_VECTOR_SIZE = NUM_HAND_LANDMARKS * 3  # 63 features (x, y, z)

# Escala canônica de referência da palma (||L9 - L0|| em coordenadas [0, 1])
# a uma distância ergonômica típica (~50 cm da webcam). Permite que limiares
# intuitivos como pinch_threshold=0.045 operem de forma invariante à distância.
REFERENCE_PALM_SCALE = 0.20
MIN_SCALE_EPSILON = 1e-6

# Pares de pinça pré-computados a cada quadro (polegar -> pontas dos dedos)
DEFAULT_PINCH_PAIRS: tuple[tuple[int, int], ...] = (
    (THUMB_TIP, INDEX_TIP),
    (THUMB_TIP, MIDDLE_TIP),
    (THUMB_TIP, RING_TIP),
    (THUMB_TIP, PINKY_TIP),
)


@dataclass(frozen=True, slots=True)
class HandFrameData:
    """Representação geométrica processada de uma mão detectada em um quadro.

    Attributes:
        handedness: Lateralidade estimada pelo MediaPipe (`'Left'` ou `'Right'`).
        landmarks_norm: Tupla com os 21 landmarks normalizados `(x, y, z)`.
        landmarks_px: Tupla com os 21 landmarks em pixels `(x_px, y_px)`.
        palm_scale: Distância euclidiana 2D entre o pulso (`0`) e a base do
            dedo médio (`9`), usada como referência de escala da mão.
        palm_normalized_distances: Dicionário mapeando pares `(idx_a, idx_b)`
            para suas distâncias euclidianas compensadas pela escala da palma.
        feature_vector: Vetor `numpy.ndarray` `float32` de shape `(63,)`
            invariante à translação (origem no pulso `0`) e à escala da palma.
    """

    handedness: str
    landmarks_norm: tuple[tuple[float, float, float], ...]
    landmarks_px: tuple[tuple[int, int], ...]
    palm_scale: float
    palm_normalized_distances: dict[tuple[int, int], float]
    feature_vector: np.ndarray

    def distance(
        self,
        idx_a: int,
        idx_b: int,
        *,
        use_3d: bool = False,
        reference_scale: float = REFERENCE_PALM_SCALE,
    ) -> float:
        """Retorna a distância euclidiana entre dois landmarks normalizada pela palma.

        Quando `reference_scale=REFERENCE_PALM_SCALE` (padrão `0.20`), a distância
        resultante mantém a mesma ordem de grandeza das coordenadas `[0, 1]` da
        imagem (compatível com `pinch_threshold = 0.045`), mas permanece invariante
        à aproximação ou afastamento da mão em relação à webcam. Para obter a razão
        adimensional pura `d / palm_scale`, passe `reference_scale=1.0`.

        Args:
            idx_a: Índice do primeiro landmark (`0` a `20`).
            idx_b: Índice do segundo landmark (`0` a `20`).
            use_3d: Se `True`, inclui a componente `z` relativa no cálculo.
            reference_scale: Fator de escala canônico da palma.

        Returns:
            Distância euclidiana normalizada pela escala da palma.
        """
        if not use_3d and reference_scale == REFERENCE_PALM_SCALE:
            pair = (idx_a, idx_b) if idx_a <= idx_b else (idx_b, idx_a)
            cached = self.palm_normalized_distances.get(pair)
            if cached is not None:
                return cached

        return LandmarkNormalizer.compute_palm_normalized_distance(
            self.landmarks_norm,
            idx_a,
            idx_b,
            palm_scale=self.palm_scale,
            use_3d=use_3d,
            reference_scale=reference_scale,
        )


class LandmarkNormalizer:
    """Utilitário sem estado para normalização geométrica dos 21 keypoints da mão."""

    @staticmethod
    def compute_palm_scale(
        landmarks_norm: Sequence[tuple[float, float, float]],
        *,
        use_3d: bool = False,
    ) -> float:
        """Calcula a escala anatômica da palma entre o pulso (`0`) e o MCP médio (`9`).

        Args:
            landmarks_norm: Sequência de 21 triplas `(x, y, z)` normalizadas.
            use_3d: Se `True`, utiliza norma euclidiana 3D; caso contrário, 2D `(x, y)`.

        Returns:
            Escala positiva da palma limitada inferiormente por `MIN_SCALE_EPSILON`.
        """
        wx, wy, wz = landmarks_norm[WRIST]
        mx, my, mz = landmarks_norm[MIDDLE_MCP]
        if use_3d:
            dist = math.sqrt((mx - wx) ** 2 + (my - wy) ** 2 + (mz - wz) ** 2)
        else:
            dist = math.hypot(mx - wx, my - wy)
        return max(dist, MIN_SCALE_EPSILON)

    @staticmethod
    def compute_palm_normalized_distance(
        landmarks_norm: Sequence[tuple[float, float, float]],
        idx_a: int,
        idx_b: int,
        *,
        palm_scale: float | None = None,
        use_3d: bool = False,
        reference_scale: float = REFERENCE_PALM_SCALE,
    ) -> float:
        """Calcula a distância euclidiana entre `idx_a` e `idx_b` normalizada pela palma.

        Args:
            landmarks_norm: Sequência dos 21 landmarks normalizados `(x, y, z)`.
            idx_a: Índice do primeiro landmark (`0..20`).
            idx_b: Índice do segundo landmark (`0..20`).
            palm_scale: Escala da palma pré-calculada (opcional).
            use_3d: Se `True`, considera `(x, y, z)`; se `False`, apenas `(x, y)`.
            reference_scale: Escala de referência da palma (`0.20` por padrão).

        Returns:
            Distância euclidiana compensada pela escala da palma.
        """
        scale = (
            max(palm_scale, MIN_SCALE_EPSILON)
            if palm_scale is not None
            else LandmarkNormalizer.compute_palm_scale(landmarks_norm, use_3d=use_3d)
        )
        ax, ay, az = landmarks_norm[idx_a]
        bx, by, bz = landmarks_norm[idx_b]
        if use_3d:
            raw_dist = math.sqrt((ax - bx) ** 2 + (ay - by) ** 2 + (az - bz) ** 2)
        else:
            raw_dist = math.hypot(ax - bx, ay - by)

        return (raw_dist / scale) * reference_scale

    @staticmethod
    def compute_feature_vector_63(
        landmarks_norm: Sequence[tuple[float, float, float]],
    ) -> np.ndarray:
        """Gera o vetor invariante de 63 features `(21 * 3)` para classificação.

        Centraliza todos os 21 pontos na origem do pulso (`landmark 0`) para obter
        invariância à translação e divide pela escala 3D da palma (`||L9 - L0||_3`)
        para obter invariância à escala/profundidade.

        Args:
            landmarks_norm: Sequência de 21 landmarks `(x, y, z)`.

        Returns:
            Array `np.ndarray` unidimensional `float32` com 63 elementos.
        """
        coords = np.asarray(landmarks_norm, dtype=np.float32)
        if coords.shape != (NUM_HAND_LANDMARKS, 3):
            raise ValueError(
                f"Esperado array de landmarks com shape ({NUM_HAND_LANDMARKS}, 3), "
                f"recebido {coords.shape}."
            )

        centered = coords - coords[WRIST]
        palm_scale_3d = max(float(np.linalg.norm(centered[MIDDLE_MCP])), MIN_SCALE_EPSILON)
        normalized = centered / palm_scale_3d
        return normalized.reshape(FEATURE_VECTOR_SIZE).astype(np.float32, copy=False)

    @classmethod
    def from_mediapipe(
        cls,
        hand_landmarks: Any,
        frame_width: int,
        frame_height: int,
        handedness: str = "Right",
    ) -> HandFrameData:
        """Constrói um `HandFrameData` completo a partir da saída do MediaPipe Hands.

        Args:
            hand_landmarks: Objeto `NormalizedLandmarkList` retornado pelo MediaPipe.
            frame_width: Largura em pixels do quadro processado.
            frame_height: Altura em pixels do quadro processado.
            handedness: Rótulo de lateralidade (`'Left'` ou `'Right'`).

        Returns:
            Instância preenchida de `HandFrameData`.
        """
        norm_list: list[tuple[float, float, float]] = []
        px_list: list[tuple[int, int]] = []

        max_x = max(frame_width - 1, 0)
        max_y = max(frame_height - 1, 0)

        for lm in hand_landmarks.landmark:
            nx, ny, nz = float(lm.x), float(lm.y), float(lm.z)
            norm_list.append((nx, ny, nz))

            px = min(max(int(round(nx * frame_width)), 0), max_x)
            py = min(max(int(round(ny * frame_height)), 0), max_y)
            px_list.append((px, py))

        landmarks_norm = tuple(norm_list)
        landmarks_px = tuple(px_list)
        palm_scale = cls.compute_palm_scale(landmarks_norm, use_3d=False)

        pinch_distances: dict[tuple[int, int], float] = {}
        for idx_a, idx_b in DEFAULT_PINCH_PAIRS:
            pair = (idx_a, idx_b) if idx_a <= idx_b else (idx_b, idx_a)
            pinch_distances[pair] = cls.compute_palm_normalized_distance(
                landmarks_norm,
                pair[0],
                pair[1],
                palm_scale=palm_scale,
                use_3d=False,
                reference_scale=REFERENCE_PALM_SCALE,
            )

        feature_vector = cls.compute_feature_vector_63(landmarks_norm)

        return HandFrameData(
            handedness=handedness,
            landmarks_norm=landmarks_norm,
            landmarks_px=landmarks_px,
            palm_scale=palm_scale,
            palm_normalized_distances=pinch_distances,
            feature_vector=feature_vector,
        )
