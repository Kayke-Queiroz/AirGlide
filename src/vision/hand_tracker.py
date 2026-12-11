"""Rastreador de mãos baseado em MediaPipe Hands.

Encapsula a inicialização da câmera e a inferência de landmarks 2D/3D das mãos,
mantendo paridade com os parâmetros utilizados pelo pipeline original (`app.py`)
e preparando uma interface limpa para os módulos de controle e teclado virtual.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(slots=True)
class HandDetectionResult:
    """Estrutura padronizada contendo o resultado de detecção de uma mão.

    Attributes:
        handedness: Rótulo de lateralidade estimada ('Left' ou 'Right').
        raw_landmarks: Objeto original `NormalizedLandmarkList` do MediaPipe.
        pixel_landmarks: Lista de 21 coordenadas `[x, y]` em pixels na imagem.
        bounding_box: Caixa delimitadora `[x_min, y_min, x_max, y_max]`.
    """

    handedness: str
    raw_landmarks: Any
    pixel_landmarks: list[list[int]]
    bounding_box: list[int]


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
        self.static_image_mode = static_image_mode
        self.max_num_hands = max_num_hands
        self.min_detection_confidence = min_detection_confidence
        self.min_tracking_confidence = min_tracking_confidence

    def process_frame(self, frame_bgr: Any) -> list[HandDetectionResult]:
        """Processa um quadro BGR e retorna as mãos detectadas.

        Args:
            frame_bgr: Matriz `numpy.ndarray` representando o quadro BGR capturado.

        Returns:
            Lista de `HandDetectionResult` para cada mão identificada no quadro.
        """
        raise NotImplementedError("Pipeline de rastreamento modular será implementado na próxima etapa.")

    def close(self) -> None:
        """Libera os recursos alocados pelo grafo do MediaPipe."""
        pass
