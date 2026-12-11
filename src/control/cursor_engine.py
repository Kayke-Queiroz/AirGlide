"""Motor de controle espacial e suavização do cursor no Windows.

Responsável por mapear coordenadas da região ativa da câmera (ROI) para a
resolução da tela do monitor, aplicando filtragem adaptativa (`OneEuroFilter`)
para eliminar jitter sem introduzir latência perceptível em movimentos rápidos,
além de gerenciar clique esquerdo e arraste sem desvio ao fechar a mão.
"""

from __future__ import annotations

from collections import deque
import ctypes
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

from OneEuroFilter import OneEuroFilter
from pynput.mouse import Button, Controller as MouseController


def _enable_windows_dpi_awareness() -> None:
    """Ativa Per-Monitor DPI Awareness no Windows para coordenadas 1:1 em pixels reais."""
    if sys.platform != "win32":
        return
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass


def _get_screen_resolution() -> tuple[int, int]:
    """Obtém a resolução `(largura, altura)` do monitor principal no sistema."""
    if sys.platform == "win32":
        try:
            width = int(ctypes.windll.user32.GetSystemMetrics(0))
            height = int(ctypes.windll.user32.GetSystemMetrics(1))
            if width > 0 and height > 0:
                return width, height
        except Exception:
            pass
    return 1920, 1080


class CursorEngine:
    """Controlador de posição e eventos de clique/arraste do mouse via gestos."""

    def __init__(self, calibration_path: str | Path = "config/calibration.json") -> None:
        """Inicializa o motor de cursor com os parâmetros de calibração.

        Args:
            calibration_path: Caminho para o arquivo JSON de calibração espacial e filtro.
        """
        _enable_windows_dpi_awareness()

        self.calibration_path = self._resolve_config_path(calibration_path)
        self.config: dict[str, Any] = self._load_calibration(self.calibration_path)

        self.screen_width, self.screen_height = _get_screen_resolution()
        self._mouse = MouseController()

        roi_cfg = self.config.get("active_roi", {})
        self.roi_x_min: float = float(roi_cfg.get("x_min", 0.15))
        self.roi_y_min: float = float(roi_cfg.get("y_min", 0.15))
        self.roi_x_max: float = float(roi_cfg.get("x_max", 0.85))
        self.roi_y_max: float = float(roi_cfg.get("y_max", 0.85))

        cam_cfg = self.config.get("camera", {})
        self._fps_target: float = max(float(cam_cfg.get("fps_target", 30.0)), 1.0)

        smooth_cfg = self.config.get("smoothing", {})
        self._min_cutoff: float = max(float(smooth_cfg.get("min_cutoff", 1.0)), 1e-3)
        self._beta: float = max(float(smooth_cfg.get("beta", 0.007)), 0.0)
        self._d_cutoff: float = max(float(smooth_cfg.get("d_cutoff", 1.0)), 1e-3)

        inter_cfg = self.config.get("interaction", {})
        self.click_cooldown_ms: float = float(inter_cfg.get("click_cooldown_ms", 250.0))
        self.debounce_frames: int = max(int(inter_cfg.get("gesture_debounce_frames", 4)), 1)

        self._filter_x = self._create_filter()
        self._filter_y = self._create_filter()
        self._drag_filter_x = self._create_filter()
        self._drag_filter_y = self._create_filter()

        self.enabled: bool = True
        self.is_dragging: bool = False
        self._left_pressed: bool = False
        self._gesture_window: deque[str] = deque(maxlen=self.debounce_frames)
        self._confirmed_gesture: str = "Open"

        curr_pos = self._mouse.position
        self._last_pointer_screen: tuple[int, int] = (int(curr_pos[0]), int(curr_pos[1]))
        self._drag_origin_screen: tuple[int, int] = self._last_pointer_screen
        self._drag_origin_palm: tuple[float, float] = (0.0, 0.0)
        self._press_start_time: float = 0.0
        self._last_release_time: float = 0.0
        self._last_update_time: float | None = None

    @staticmethod
    def _resolve_config_path(path: str | Path) -> Path:
        candidate = Path(path)
        if candidate.exists():
            return candidate
        project_root = Path(__file__).resolve().parents[2]
        fallback = project_root / candidate
        return fallback if fallback.exists() else candidate

    @staticmethod
    def _load_calibration(path: Path) -> dict[str, Any]:
        if path.exists():
            with open(path, encoding="utf-8") as f:
                return json.load(f)
        return {}

    def _create_filter(self) -> OneEuroFilter:
        return OneEuroFilter(
            freq=self._fps_target,
            mincutoff=self._min_cutoff,
            beta=self._beta,
            dcutoff=self._d_cutoff,
        )

    def _raw_roi_to_screen(self, norm_x: float, norm_y: float) -> tuple[float, float]:
        """Converte coordenadas normalizadas `[0, 1]` da câmera em pixels brutos via ROI."""
        roi_w = max(self.roi_x_max - self.roi_x_min, 1e-4)
        roi_h = max(self.roi_y_max - self.roi_y_min, 1e-4)

        rel_x = min(max((norm_x - self.roi_x_min) / roi_w, 0.0), 1.0)
        rel_y = min(max((norm_y - self.roi_y_min) / roi_h, 0.0), 1.0)

        raw_x = rel_x * float(self.screen_width - 1)
        raw_y = rel_y * float(self.screen_height - 1)
        return raw_x, raw_y

    def map_to_screen(self, norm_x: float, norm_y: float, timestamp: float) -> tuple[int, int]:
        """Converte coordenadas normalizadas da ROI em pixels de tela suavizados.

        Args:
            norm_x: Coordenada horizontal normalizada `[0.0, 1.0]`.
            norm_y: Coordenada vertical normalizada `[0.0, 1.0]`.
            timestamp: Instante da amostra em segundos para o filtro OneEuro.

        Returns:
            Tupla `(screen_x, screen_y)` em pixels do monitor ativo.
        """
        if self._last_update_time is not None and (timestamp - self._last_update_time) > 0.5:
            self._filter_x.reset()
            self._filter_y.reset()
        self._last_update_time = timestamp

        raw_x, raw_y = self._raw_roi_to_screen(norm_x, norm_y)
        smooth_x = self._filter_x(raw_x, timestamp)
        smooth_y = self._filter_y(raw_y, timestamp)

        screen_x = min(max(int(round(smooth_x)), 0), self.screen_width - 1)
        screen_y = min(max(int(round(smooth_y)), 0), self.screen_height - 1)
        return screen_x, screen_y

    def update_pointer(self, screen_x: int, screen_y: int) -> None:
        """Atualiza a posição física do cursor no sistema operacional.

        Args:
            screen_x: Posição X de destino na tela.
            screen_y: Posição Y de destino na tela.
        """
        target_x = min(max(int(screen_x), 0), self.screen_width - 1)
        target_y = min(max(int(screen_y), 0), self.screen_height - 1)
        self._mouse.position = (target_x, target_y)

    def toggle_enabled(self) -> bool:
        """Alterna a ativação do controle do mouse, liberando cliques pendentes ao pausar."""
        self.enabled = not self.enabled
        if not self.enabled:
            self.release_all()
        return self.enabled

    def release_all(self) -> None:
        """Libera botões pressionados e reinicia estados transitórios de rastreamento."""
        if self._left_pressed:
            try:
                self._mouse.release(Button.left)
            except Exception:
                pass
            self._left_pressed = False
            self._last_release_time = time.perf_counter()

        self.is_dragging = False
        self._gesture_window.clear()
        self._confirmed_gesture = "Open"
        self._filter_x.reset()
        self._filter_y.reset()
        self._drag_filter_x.reset()
        self._drag_filter_y.reset()
        self._last_update_time = None

    def process_gesture(
        self,
        gesture_label: str,
        index_tip_norm: tuple[float, float],
        palm_anchor_norm: tuple[float, float],
        timestamp: float | None = None,
    ) -> str:
        """Atualiza cursor e cliques conforme o gesto detectado.

        Usa a ponta do indicador (`Pointer`) para movimentação fina e congela o
        alvo durante o fechamento dos dedos (`Close`), ancorando arrastes na base
        do indicador para impedir desvios involuntários no momento do clique.

        Args:
            gesture_label: Rótulo estático classificado (`'Open'`, `'Pointer'`, `'Close'`, `'OK'`).
            index_tip_norm: Coordenada `(x, y)` normalizada da ponta do indicador (landmark 8).
            palm_anchor_norm: Coordenada `(x, y)` normalizada da articulação base (landmark 5).
            timestamp: Instante atual em segundos (`time.perf_counter()` se omitido).

        Returns:
            String curta descrevendo o estado ativo para exibição no HUD.
        """
        if not self.enabled:
            return "PAUSED"

        now = time.perf_counter() if timestamp is None else timestamp

        self._gesture_window.append(gesture_label)
        if (
            len(self._gesture_window) == self.debounce_frames
            and len(set(self._gesture_window)) == 1
        ):
            self._confirmed_gesture = gesture_label

        # Se o usuário saiu de Close para outro gesto confirmado, solta o botão esquerdo
        if self._left_pressed and self._confirmed_gesture != "Close":
            self._mouse.release(Button.left)
            self._left_pressed = False
            self.is_dragging = False
            self._last_release_time = now
            self._filter_x.reset()
            self._filter_y.reset()

        # Movimentação fina apenas quando o gesto atual é Pointer (evita puxar o cursor ao fechar o punho)
        if gesture_label == "Pointer" and not self._left_pressed:
            sx, sy = self.map_to_screen(index_tip_norm[0], index_tip_norm[1], now)
            self.update_pointer(sx, sy)
            self._last_pointer_screen = (sx, sy)
            return "MOVING"

        # Clique esquerdo ou arraste contínuo com a mão fechada
        if self._confirmed_gesture == "Close":
            palm_raw_x, palm_raw_y = self._raw_roi_to_screen(
                palm_anchor_norm[0], palm_anchor_norm[1]
            )
            if not self._left_pressed:
                elapsed_ms = (now - self._last_release_time) * 1000.0
                if elapsed_ms >= self.click_cooldown_ms:
                    curr_x, curr_y = self._mouse.position
                    self._last_pointer_screen = (int(curr_x), int(curr_y))
                    self._mouse.press(Button.left)
                    self._left_pressed = True
                    self.is_dragging = False
                    self._press_start_time = now
                    self._drag_origin_screen = self._last_pointer_screen
                    self._drag_origin_palm = (palm_raw_x, palm_raw_y)
                    self._drag_filter_x.reset()
                    self._drag_filter_y.reset()
                return "CLICK"

            # Já pressionado: verifica se superou zona morta para iniciar arraste
            dx = palm_raw_x - self._drag_origin_palm[0]
            dy = palm_raw_y - self._drag_origin_palm[1]
            if not self.is_dragging:
                if math.hypot(dx, dy) > 18.0 and (now - self._press_start_time) >= 0.18:
                    self.is_dragging = True

            if self.is_dragging:
                target_x = self._drag_origin_screen[0] + dx
                target_y = self._drag_origin_screen[1] + dy
                smooth_x = self._drag_filter_x(target_x, now)
                smooth_y = self._drag_filter_y(target_y, now)
                sx = min(max(int(round(smooth_x)), 0), self.screen_width - 1)
                sy = min(max(int(round(smooth_y)), 0), self.screen_height - 1)
                self.update_pointer(sx, sy)
                self._last_pointer_screen = (sx, sy)
                return "DRAGGING"

            return "HOLDING"

        return "IDLE"
