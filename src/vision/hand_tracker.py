"""Rastreador de mãos baseado em MediaPipe Hands.

Encapsula a inicialização da câmera/detector e a inferência de landmarks 2D/3D das mãos,
mantendo paridade com os parâmetros utilizados pelo pipeline original (`app.py`),
corrigindo caminhos com acentuação no Windows (formato curto 8.3) e preparando
uma interface limpa para os módulos de controle e teclado virtual.
"""

from __future__ import annotations

import ctypes
from dataclasses import dataclass
import os
import sys
from typing import Any

import cv2 as cv
import numpy as np


def ensure_mediapipe_windows_short_path() -> None:
    """Converte o caminho interno do MediaPipe para formato curto 8.3 no Windows.

    O backend C++ do MediaPipe falha ao abrir grafos `.binarypb` e modelos `.tflite`
    quando o ambiente virtual está localizado em diretórios com caracteres não-ASCII
    (como `Área de Trabalho`). Esta função ajusta `solution_base.__file__` para seu
    equivalente ASCII 8.3 antes da inicialização dos grafos.
    """
    if sys.platform != "win32":
        return

    try:
        from mediapipe.python import solution_base

        mp_file = os.path.abspath(solution_base.__file__)
        try:
            mp_file.encode("ascii")
            return
        except UnicodeEncodeError:
            pass

        get_short_path = ctypes.windll.kernel32.GetShortPathNameW
        buf_len = get_short_path(mp_file, None, 0)
        if buf_len > 0:
            buf = ctypes.create_unicode_buffer(buf_len)
            if get_short_path(mp_file, buf, buf_len) > 0:
                solution_base.__file__ = buf.value
    except Exception:
        pass


@dataclass(slots=True)
class HandDetectionResult:
    """Estrutura padronizada contendo o resultado de detecção de uma mão.

    Attributes:
        handedness: Rótulo de lateralidade estimada ('Left' ou 'Right').
        raw_landmarks: Objeto original `NormalizedLandmarkList` do MediaPipe.
        pixel_landmarks: Lista de 21 coordenadas `[x, y]` em pixels na imagem.
        bounding_box: Caixa delimitadora `[x_min, y_min, x_max, y_max]`.
        normalized_landmarks: Lista de 21 coordenadas `(x, y)` normalizadas `[0.0, 1.0]`.
    """

    handedness: str
    raw_landmarks: Any
    pixel_landmarks: list[list[int]]
    bounding_box: list[int]
    normalized_landmarks: list[tuple[float, float]]


class HandTracker:
    """Gerencia a detecção contínua de mãos em quadros BGR do OpenCV.

    Esta classe isola a dependência direta do MediaPipe para facilitar testes,
    calibração dinâmica via `config/calibration.json` e futuras migrações de
    backend de inferência.
    """

    def __init__(
        self,
        static_image_mode: bool = False,
        max_num_hands: int = 1,
        min_detection_confidence: float = 0.7,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        """Inicializa os parâmetros de configuração do detector de mãos.

        Args:
            static_image_mode: Se verdadeiro, trata cada quadro de forma independente.
            max_num_hands: Número máximo de mãos rastreadas simultaneamente.
            min_detection_confidence: Confiança mínima para detecção inicial.
            min_tracking_confidence: Confiança mínima para rastreamento entre quadros.
        """
        ensure_mediapipe_windows_short_path()
        import mediapipe as mp

        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = float(min_detection_confidence)
        self.min_tracking_confidence = float(min_tracking_confidence)

        self._mp_hands = mp.solutions.hands
        self._hands = self._mp_hands.Hands(
            static_image_mode=self.static_image_mode,
            max_num_hands=self.max_num_hands,
            min_detection_confidence=self.min_detection_confidence,
            min_tracking_confidence=self.min_tracking_confidence,
        )

    def process_frame(self, frame_bgr: Any) -> list[HandDetectionResult]:
        """Processa um quadro BGR e retorna as mãos detectadas.

        Args:
            frame_bgr: Matriz `numpy.ndarray` representando o quadro BGR capturado.

        Returns:
            Lista de `HandDetectionResult` para cada mão identificada no quadro.
        """
        image_height, image_width = frame_bgr.shape[0], frame_bgr.shape[1]
        image_rgb = cv.cvtColor(frame_bgr, cv.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False
        results = self._hands.process(image_rgb)
        image_rgb.flags.writeable = True

        detections: list[HandDetectionResult] = []
        if results.multi_hand_landmarks is None or results.multi_handedness is None:
            return detections

        for hand_landmarks, handedness_info in zip(
            results.multi_hand_landmarks, results.multi_handedness
        ):
            norm_coords: list[tuple[float, float]] = []
            pixel_coords: list[list[int]] = []

            for lm in hand_landmarks.landmark:
                norm_coords.append((float(lm.x), float(lm.y)))
                px = min(max(int(lm.x * image_width), 0), image_width - 1)
                py = min(max(int(lm.y * image_height), 0), image_height - 1)
                pixel_coords.append([px, py])

            landmark_array = np.array(pixel_coords, dtype=np.int32)
            x, y, w, h = cv.boundingRect(landmark_array)
            brect = [int(x), int(y), int(x + w), int(y + h)]

            label = handedness_info.classification[0].label
            detections.append(
                HandDetectionResult(
                    handedness=label,
                    raw_landmarks=hand_landmarks,
                    pixel_landmarks=pixel_coords,
                    bounding_box=brect,
                    normalized_landmarks=norm_coords,
                )
            )

        return detections

    def close(self) -> None:
        """Libera os recursos alocados pelo grafo do MediaPipe."""
        if getattr(self, "_hands", None) is not None:
            self._hands.close()
