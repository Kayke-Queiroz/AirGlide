"""Motor completo de controle do cursor no Windows por visão computacional.

Implementa:
- Suavização independente nos eixos X e Y via `OneEuroFilter` para eliminar
  tremor fisiológico sem introduzir atraso perceptível em movimentos rápidos;
- Mapeamento espacial do centro estável da palma (landmark `9`) dentro da ROI
  configurada em `config/calibration.json` para a resolução real do monitor
  Windows (`ctypes.windll.user32.GetSystemMetrics`);
- Máquina de estados finitos (FSM) com alternância Ativo/Repouso por punho
  fechado contínuo (1.0 s), movimentação contínua, clique esquerdo, Drag & Drop
  temporizado, clique direito e rolagem vertical contínua.
"""

from __future__ import annotations

import ctypes
import enum
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from OneEuroFilter import OneEuroFilter
from pynput.mouse import Button, Controller as MouseController

from src.vision.normalizer import (
    HandFrameData,
    INDEX_MCP,
    INDEX_PIP,
    INDEX_TIP,
    MIDDLE_MCP,
    MIDDLE_PIP,
    MIDDLE_TIP,
    PINKY_MCP,
    PINKY_PIP,
    PINKY_TIP,
    RING_MCP,
    RING_PIP,
    RING_TIP,
    THUMB_TIP,
    WRIST,
)

# Constantes da API Win32 para GetSystemMetrics
SM_CXSCREEN = 0
SM_CYSCREEN = 1

# Pares (MCP, PIP, TIP) dos quatro dedos longos para detecção geométrica de punho fechado
_FINGER_CHAINS: tuple[tuple[int, int, int], ...] = (
    (INDEX_MCP, INDEX_PIP, INDEX_TIP),
    (MIDDLE_MCP, MIDDLE_PIP, MIDDLE_TIP),
    (RING_MCP, RING_PIP, RING_TIP),
    (PINKY_MCP, PINKY_PIP, PINKY_TIP),
)


class MouseBackend(Protocol):
    """Protocolo de desacoplamento para controlador de mouse (facilita testes)."""

    @property
    def position(self) -> tuple[int, int]: ...

    @position.setter
    def position(self, value: tuple[int, int]) -> None: ...

    def press(self, button: Button) -> None: ...

    def release(self, button: Button) -> None: ...

    def click(self, button: Button, count: int = 1) -> None: ...

    def scroll(self, dx: int | float, dy: int | float) -> None: ...


class CursorState(str, enum.Enum):
    """Estados operacionais primários exibidos no HUD e gerenciados pela FSM."""

    IDLE = "REPOUSO"
    ACTIVE = "ATIVO"
    DRAGGING = "ARRASTANDO"


@dataclass(frozen=True, slots=True)
class ROIConfig:
    """Limites normalizados `[0.0, 1.0]` da região ativa na imagem da webcam."""

    x_min: float = 0.2
    x_max: float = 0.8
    y_min: float = 0.2
    y_max: float = 0.8

    @property
    def width(self) -> float:
        """Largura normalizada útil da ROI."""
        return max(self.x_max - self.x_min, 1e-6)

    @property
    def height(self) -> float:
        """Altura normalizada útil da ROI."""
        return max(self.y_max - self.y_min, 1e-6)


@dataclass(frozen=True, slots=True)
class CursorFeedback:
    """Instantâneo de telemetria retornado a cada atualização do `CursorEngine`.

    Attributes:
        state: Estado atual da máquina (`ATIVO`, `REPOUSO` ou `ARRASTANDO`).
        screen_position: Posição `(x, y)` em pixels enviada ao sistema, se aplicável.
        anchor_px: Coordenada `(x, y)` em pixels do landmark `9` na imagem da câmera.
        fist_hold_progress: Progresso `[0.0, 1.0]` do gesto de punho fechado (1.0 s).
        is_fist_detected: Indica se a mão fechada está sendo detectada no quadro atual.
        action_label: Rótulo curto da última ação ativa para feedback visual no HUD.
    """

    state: CursorState
    screen_position: tuple[int, int] | None
    anchor_px: tuple[int, int] | None
    fist_hold_progress: float
    is_fist_detected: bool
    action_label: str = ""


def _enable_windows_dpi_awareness() -> None:
    """Ativa DPI Awareness no Windows para evitar offset em telas com escala 125%/150%."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def get_windows_screen_resolution() -> tuple[int, int]:
    """Obtém a resolução real `(largura, altura)` do monitor principal no Windows.

    Returns:
        Tupla `(screen_width, screen_height)` em pixels físicos.
    """
    _enable_windows_dpi_awareness()
    if sys.platform == "win32":
        user32 = ctypes.windll.user32
        width = int(user32.GetSystemMetrics(SM_CXSCREEN))
        height = int(user32.GetSystemMetrics(SM_CYSCREEN))
        if width > 0 and height > 0:
            return width, height
    return 1920, 1080


class CursorEngine:
    """Motor de controle de mouse por gestos com suavização `OneEuroFilter` e FSM."""

    def __init__(
        self,
        calibration_path: str | Path = "config/calibration.json",
        *,
        mouse_controller: MouseBackend | None = None,
        screen_resolution: tuple[int, int] | None = None,
        initial_state: CursorState = CursorState.ACTIVE,
        fist_toggle_seconds: float = 1.0,
        filter_freq: float = 30.0,
        filter_mincutoff: float = 1.1,
        filter_beta: float = 4.0,
        filter_dcutoff: float = 1.0,
        scroll_gain: float = 18.0,
        right_click_cooldown: float = 0.35,
    ) -> None:
        """Inicializa o motor do cursor, filtros OneEuro e calibração espacial.

        Args:
            calibration_path: Caminho para `config/calibration.json`.
            mouse_controller: Instância opcional compatível com `pynput.mouse.Controller`.
            screen_resolution: Sobrescrita opcional `(largura, altura)` do monitor.
            initial_state: Estado inicial da FSM (padrão `CursorState.ACTIVE`).
            fist_toggle_seconds: Tempo contínuo de punho fechado para alternar modo (`1.0` s).
            filter_freq: Frequência nominal inicial de amostragem em Hz para o `OneEuroFilter`.
            filter_mincutoff: Frequência de corte mínima (Hz) para supressão de tremor parado.
            filter_beta: Ganho de velocidade do `OneEuroFilter` no domínio `[0, 1]` para zero lag.
            filter_dcutoff: Frequência de corte da derivada no `OneEuroFilter`.
            scroll_gain: Fator multiplicador do deslocamento vertical `Δy` na rolagem.
            right_click_cooldown: Intervalo mínimo em segundos entre cliques direitos.
        """
        self.calibration_path = Path(calibration_path)
        self.roi = ROIConfig()
        self.pinch_threshold: float = 0.045
        self.drag_hold_seconds: float = 0.35
        self.load_calibration()

        self.screen_width, self.screen_height = (
            screen_resolution if screen_resolution is not None else get_windows_screen_resolution()
        )
        self._mouse: MouseBackend = (
            mouse_controller if mouse_controller is not None else MouseController()
        )

        self.state: CursorState = initial_state
        self.fist_toggle_seconds = fist_toggle_seconds
        self.scroll_gain = scroll_gain
        self.right_click_cooldown = right_click_cooldown

        # Filtros OneEuro independentes para X e Y no espaço normalizado [0.0, 1.0]
        self._filter_x = OneEuroFilter(
            freq=filter_freq,
            mincutoff=filter_mincutoff,
            beta=filter_beta,
            dcutoff=filter_dcutoff,
        )
        self._filter_y = OneEuroFilter(
            freq=filter_freq,
            mincutoff=filter_mincutoff,
            beta=filter_beta,
            dcutoff=filter_dcutoff,
        )

        # Estado interno do toggle por punho fechado (1.0 s)
        self._fist_start_time: float | None = None
        self._fist_toggle_latched: bool = False

        # Estado interno de pinça esquerda (clique vs drag & drop)
        self._left_pinch_start: float | None = None
        self._is_left_button_pressed: bool = False
        self._missing_hand_since: float | None = None

        # Estado interno de clique direito e scroll vertical
        self._right_pinch_latched: bool = False
        self._last_right_click_time: float = -1e9
        self._scroll_active: bool = False
        self._scroll_prev_y: float | None = None

        # Feedback visual temporário para eventos instantâneos (ex.: cliques/toggle)
        self._flash_label: str = ""
        self._flash_until: float = 0.0

    def load_calibration(self) -> None:
        """Carrega `roi`, `pinch_threshold` e `drag_hold_seconds` do JSON de calibração."""
        if not self.calibration_path.exists():
            return

        with self.calibration_path.open("r", encoding="utf-8") as fp:
            data = json.load(fp)

        roi_data = data.get("roi", {})
        self.roi = ROIConfig(
            x_min=float(roi_data.get("x_min", 0.2)),
            x_max=float(roi_data.get("x_max", 0.8)),
            y_min=float(roi_data.get("y_min", 0.2)),
            y_max=float(roi_data.get("y_max", 0.8)),
        )
        self.pinch_threshold = float(data.get("pinch_threshold", 0.045))
        self.drag_hold_seconds = float(data.get("drag_hold_seconds", 0.35))

    def reset_filters(self) -> None:
        """Reinicia o histórico interno dos filtros `OneEuroFilter` de ambos os eixos."""
        self._filter_x.reset()
        self._filter_y.reset()

    def release_all(self) -> None:
        """Garante que nenhum botão do mouse permaneça pressionado ao pausar ou encerrar."""
        if self._is_left_button_pressed:
            self._mouse.release(Button.left)
            self._is_left_button_pressed = False
        self._left_pinch_start = None
        self._scroll_active = False
        self._scroll_prev_y = None
        self._right_pinch_latched = False
        if self.state == CursorState.DRAGGING:
            self.state = CursorState.ACTIVE

    @staticmethod
    def is_closed_fist(hand: HandFrameData) -> bool:
        """Detecta geometricamente o gesto de mão fechada (punho).

        Verifica se todos os quatro dedos longos (`8`, `12`, `16`, `20`) estão
        dobrados em direção à palma/pulso, garantindo que pinças isoladas (com
        outros dedos relaxados ou estendidos) não disparem falsos positivos.

        Args:
            hand: Dados geométricos normalizados da mão no quadro atual.

        Returns:
            `True` se todos os quatro dedos estiverem recolhidos em punho fechado.
        """
        lm = hand.landmarks_norm
        wx, wy, _ = lm[WRIST]
        max_tip_to_mcp = hand.palm_scale * 0.95

        for mcp_idx, pip_idx, tip_idx in _FINGER_CHAINS:
            mx, my, _ = lm[mcp_idx]
            px, py, _ = lm[pip_idx]
            tx, ty, _ = lm[tip_idx]

            tip_to_wrist = math.hypot(tx - wx, ty - wy)
            pip_to_wrist = math.hypot(px - wx, py - wy)
            tip_to_mcp = math.hypot(tx - mx, ty - my)

            # No punho fechado, a ponta fica mais próxima do pulso que a articulação PIP
            # (com pequena margem de 5% para inclinação frontal) e próxima à base MCP.
            if tip_to_wrist > pip_to_wrist * 1.05 or tip_to_mcp > max_tip_to_mcp:
                return False

        return True

    def map_palm_to_screen(
        self,
        hand: HandFrameData,
        timestamp: float,
    ) -> tuple[int, int]:
        """Mapeia o landmark `9` da ROI para pixels da tela com suavização `OneEuroFilter`.

        Args:
            hand: Estrutura `HandFrameData` do quadro atual.
            timestamp: Instante monotônico em segundos.

        Returns:
            Coordenada `(screen_x, screen_y)` limitada às bordas do monitor Windows.
        """
        raw_x, raw_y, _ = hand.landmarks_norm[MIDDLE_MCP]

        roi_norm_x = (raw_x - self.roi.x_min) / self.roi.width
        roi_norm_y = (raw_y - self.roi.y_min) / self.roi.height

        clamped_x = min(max(roi_norm_x, 0.0), 1.0)
        clamped_y = min(max(roi_norm_y, 0.0), 1.0)

        smooth_x = min(max(float(self._filter_x(clamped_x, timestamp)), 0.0), 1.0)
        smooth_y = min(max(float(self._filter_y(clamped_y, timestamp)), 0.0), 1.0)

        screen_x = int(round(smooth_x * (self.screen_width - 1)))
        screen_y = int(round(smooth_y * (self.screen_height - 1)))
        return screen_x, screen_y

    def _set_flash(self, label: str, now: float, duration: float = 0.45) -> None:
        """Define uma mensagem transitória de feedback visual para o HUD."""
        self._flash_label = label
        self._flash_until = now + duration

    def _current_action_label(self, now: float, live_label: str = "") -> str:
        """Prioriza o rótulo de ação contínua atual ou um evento recente."""
        if live_label:
            return live_label
        if now < self._flash_until:
            return self._flash_label
        return ""

    def _update_fist_toggle(self, is_fist: bool, now: float) -> tuple[float, bool]:
        """Atualiza o temporizador contínuo de 1.0s para alternar Repouso <-> Ativo.

        Args:
            is_fist: Se o punho fechado foi detectado neste quadro.
            now: Timestamp monotônico atual em segundos.

        Returns:
            Tupla `(progresso_0_a_1, alternou_neste_quadro)`.
        """
        if not is_fist:
            self._fist_start_time = None
            self._fist_toggle_latched = False
            return 0.0, False

        if self._fist_toggle_latched:
            return 1.0, False

        if self._fist_start_time is None:
            self._fist_start_time = now

        elapsed = max(now - self._fist_start_time, 0.0)
        progress = min(elapsed / self.fist_toggle_seconds, 1.0)

        if elapsed >= self.fist_toggle_seconds:
            self._fist_toggle_latched = True
            if self.state == CursorState.IDLE:
                self.reset_filters()
                self.state = CursorState.ACTIVE
                self._set_flash("MODO ATIVO", now, duration=0.8)
            else:
                self.release_all()
                self.state = CursorState.IDLE
                self._set_flash("MODO REPOUSO", now, duration=0.8)
            return 1.0, True

        return progress, False

    def update(
        self,
        hand: HandFrameData | None,
        timestamp: float | None = None,
    ) -> CursorFeedback:
        """Executa um passo da máquina de estados do cursor para o quadro atual.

        Args:
            hand: Dados da mão detectada ou `None` quando nenhuma mão está visível.
            timestamp: Instante atual em segundos (usa `time.perf_counter()` se omitido).

        Returns:
            Objeto `CursorFeedback` descrevendo o estado atual e ações disparadas.
        """
        now = time.perf_counter() if timestamp is None else timestamp

        # Tratamento seguro de perda de detecção da mão
        if hand is None:
            self._fist_start_time = None
            self._fist_toggle_latched = False
            self._scroll_active = False
            self._scroll_prev_y = None
            self._right_pinch_latched = False

            if self._is_left_button_pressed:
                if self._missing_hand_since is None:
                    self._missing_hand_since = now
                elif (now - self._missing_hand_since) >= 0.25:
                    self.release_all()
            else:
                self._left_pinch_start = None

            return CursorFeedback(
                state=self.state,
                screen_position=None,
                anchor_px=None,
                fist_hold_progress=0.0,
                is_fist_detected=False,
                action_label=self._current_action_label(now),
            )

        self._missing_hand_since = None
        anchor_px = hand.landmarks_px[MIDDLE_MCP]

        # 1. Verifica gesto de punho fechado (alternância Repouso <-> Ativo em 1.0s)
        is_fist = self.is_closed_fist(hand)
        fist_progress, toggled_now = self._update_fist_toggle(is_fist, now)

        if self.state == CursorState.IDLE:
            return CursorFeedback(
                state=self.state,
                screen_position=None,
                anchor_px=anchor_px,
                fist_hold_progress=fist_progress,
                is_fist_detected=is_fist,
                action_label=self._current_action_label(
                    now,
                    "ALTERNANDO PARA ATIVO..." if (is_fist and not toggled_now) else "",
                ),
            )

        # Se o usuário está fechando o punho enquanto ativo (sem arraste ativo),
        # pausa cliques acidentais e exibe o progresso visual de entrada em repouso.
        if is_fist and not self._is_left_button_pressed:
            self._left_pinch_start = None
            self._scroll_active = False
            self._scroll_prev_y = None
            return CursorFeedback(
                state=self.state,
                screen_position=None,
                anchor_px=anchor_px,
                fist_hold_progress=fist_progress,
                is_fist_detected=True,
                action_label=self._current_action_label(
                    now,
                    "ENTRANDO EM REPOUSO..." if not toggled_now else "",
                ),
            )

        # 2. Distâncias das pinças normalizadas pela escala da palma
        dist_left = hand.distance(THUMB_TIP, INDEX_TIP)
        dist_right = hand.distance(THUMB_TIP, MIDDLE_TIP)
        dist_scroll = hand.distance(THUMB_TIP, RING_TIP)

        # Histerese leve (25%) na liberação evita queda de arraste por ruído de 1 frame
        release_threshold = self.pinch_threshold * 1.25
        palm_y = hand.landmarks_norm[MIDDLE_MCP][1]

        # 3. Máquina de estados de interação quando ATIVO ou ARRASTANDO
        # 3a. Se já estiver em Drag & Drop ativo (botão esquerdo mantido pressionado)
        if self._is_left_button_pressed:
            screen_pos = self.map_palm_to_screen(hand, now)
            self._mouse.position = screen_pos

            if dist_left > release_threshold:
                self._mouse.release(Button.left)
                self._is_left_button_pressed = False
                self._left_pinch_start = None
                self.state = CursorState.ACTIVE
                self._set_flash("SOLTOU ARRASTE", now)
                return CursorFeedback(
                    state=self.state,
                    screen_position=screen_pos,
                    anchor_px=anchor_px,
                    fist_hold_progress=0.0,
                    is_fist_detected=False,
                    action_label=self._current_action_label(now),
                )

            self.state = CursorState.DRAGGING
            return CursorFeedback(
                state=self.state,
                screen_position=screen_pos,
                anchor_px=anchor_px,
                fist_hold_progress=0.0,
                is_fist_detected=False,
                action_label="DRAG & DROP",
            )

        # 3b. Se estiver em rolagem vertical ativa (polegar 4 + anelar 16)
        if self._scroll_active:
            if dist_scroll <= release_threshold:
                if self._scroll_prev_y is not None:
                    delta_y = self._scroll_prev_y - palm_y
                    if abs(delta_y) >= 0.0015:
                        self._mouse.scroll(0, delta_y * self.scroll_gain)
                        self._scroll_prev_y = palm_y
                else:
                    self._scroll_prev_y = palm_y

                return CursorFeedback(
                    state=self.state,
                    screen_position=None,
                    anchor_px=anchor_px,
                    fist_hold_progress=0.0,
                    is_fist_detected=False,
                    action_label="SCROLL VERTICAL",
                )

            self._scroll_active = False
            self._scroll_prev_y = None
            self.reset_filters()

        # 3c. Movimentação contínua suavizada do cursor
        screen_pos = self.map_palm_to_screen(hand, now)
        self._mouse.position = screen_pos

        # 3d. Pinça Esquerda (polegar 4 + indicador 8): Clique curto vs Drag & Drop
        if self._left_pinch_start is not None:
            if dist_left <= release_threshold:
                held_time = now - self._left_pinch_start
                if held_time >= self.drag_hold_seconds:
                    self._mouse.press(Button.left)
                    self._is_left_button_pressed = True
                    self.state = CursorState.DRAGGING
                    return CursorFeedback(
                        state=self.state,
                        screen_position=screen_pos,
                        anchor_px=anchor_px,
                        fist_hold_progress=0.0,
                        is_fist_detected=False,
                        action_label="DRAG & DROP",
                    )
                return CursorFeedback(
                    state=self.state,
                    screen_position=screen_pos,
                    anchor_px=anchor_px,
                    fist_hold_progress=0.0,
                    is_fist_detected=False,
                    action_label="PINCA ESQ...",
                )

            # Soltou antes de drag_hold_seconds -> Clique esquerdo simples
            self._left_pinch_start = None
            self._mouse.click(Button.left, 1)
            self._set_flash("CLIQUE ESQUERDO", now)
            return CursorFeedback(
                state=self.state,
                screen_position=screen_pos,
                anchor_px=anchor_px,
                fist_hold_progress=0.0,
                is_fist_detected=False,
                action_label=self._current_action_label(now),
            )

        # Início de nova pinça: escolhe a menor distância abaixo de pinch_threshold
        min_pinch = min(dist_left, dist_right, dist_scroll)
        if dist_right > release_threshold:
            self._right_pinch_latched = False

        if min_pinch < self.pinch_threshold:
            if dist_left == min_pinch:
                self._left_pinch_start = now
                return CursorFeedback(
                    state=self.state,
                    screen_position=screen_pos,
                    anchor_px=anchor_px,
                    fist_hold_progress=0.0,
                    is_fist_detected=False,
                    action_label="PINCA ESQ...",
                )

            if dist_right == min_pinch:
                if (
                    not self._right_pinch_latched
                    and (now - self._last_right_click_time) >= self.right_click_cooldown
                ):
                    self._mouse.click(Button.right, 1)
                    self._right_pinch_latched = True
                    self._last_right_click_time = now
                    self._set_flash("CLIQUE DIREITO", now)

            elif dist_scroll == min_pinch:
                self._scroll_active = True
                self._scroll_prev_y = palm_y
                return CursorFeedback(
                    state=self.state,
                    screen_position=screen_pos,
                    anchor_px=anchor_px,
                    fist_hold_progress=0.0,
                    is_fist_detected=False,
                    action_label="SCROLL VERTICAL",
                )

        return CursorFeedback(
            state=self.state,
            screen_position=screen_pos,
            anchor_px=anchor_px,
            fist_hold_progress=0.0,
            is_fist_detected=False,
            action_label=self._current_action_label(now),
        )
