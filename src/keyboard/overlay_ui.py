"""Overlay transparente sem roubo de foco para o teclado virtual Swipe-to-Type.

Implementado em PyQt6 com as flags de janela exigidas pelo Windows para operar
sobre qualquer aplicativo ativo sem capturar foco nem interceptar cliques do SO:
- `FramelessWindowHint`
- `WindowStaysOnTopHint`
- `WindowDoesNotAcceptFocus`
- `WindowTransparentForInput`
- `WA_TranslucentBackground`

Toda comunicação entre a thread de visão computacional e o widget gráfico ocorre
exclusivamente via sinais `pyqtSignal` thread-safe.
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal, pyqtSlot
from PyQt6.QtGui import (
    QColor,
    QFont,
    QGuiApplication,
    QPainter,
    QPainterPath,
    QPen,
)
from PyQt6.QtWidgets import QWidget

from src.keyboard.swipe_decoder import (
    KEY_HEIGHT_NORM,
    KEY_WIDTH_NORM,
    QWERTY_LAYOUT,
    find_nearest_key,
)


class VirtualKeyboardOverlay(QWidget):
    """Janela translúcida always-on-top posicionada na metade inferior da tela."""

    _sig_set_visible = pyqtSignal(bool)
    _sig_update_finger = pyqtSignal(float, float, bool)
    _sig_add_trace_point = pyqtSignal(float, float)
    _sig_clear_trace = pyqtSignal()
    _sig_set_suggestions = pyqtSignal(list)

    # Fração vertical reservada à barra superior de sugestões dentro do overlay
    SUGGESTION_BAR_RATIO: float = 0.19

    def __init__(self, parent: QWidget | None = None) -> None:
        """Configura flags sem foco, geometria na metade inferior e sinais PyQt6."""
        super().__init__(parent)

        window_flags = (
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput
            | Qt.WindowType.Tool
        )
        self.setWindowFlags(window_flags)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._finger_norm: tuple[float, float] | None = None
        self._hovered_key: str | None = None
        self._trace_points: list[tuple[float, float]] = []
        self._suggestions: list[str] = []

        self._sig_set_visible.connect(self._on_set_visible)
        self._sig_update_finger.connect(self._on_update_finger)
        self._sig_add_trace_point.connect(self._on_add_trace_point)
        self._sig_clear_trace.connect(self._on_clear_trace)
        self._sig_set_suggestions.connect(self._on_set_suggestions)

        self._position_on_bottom_half()

    def _position_on_bottom_half(self) -> None:
        """Posiciona o overlay centralizado horizontalmente na metade inferior do monitor."""
        primary_screen = QGuiApplication.primaryScreen()
        if primary_screen is not None:
            geom = primary_screen.geometry()
            scr_x, scr_y, scr_w, scr_h = geom.x(), geom.y(), geom.width(), geom.height()
        else:
            scr_x, scr_y, scr_w, scr_h = 0, 0, 1440, 900

        overlay_w = int(scr_w * 0.80)
        overlay_h = int(scr_h * 0.45)
        pos_x = scr_x + (scr_w - overlay_w) // 2
        pos_y = scr_y + (scr_h // 2) + max((scr_h // 2 - overlay_h) // 2, 0)
        self.setGeometry(pos_x, pos_y, overlay_w, overlay_h)

    # -------------------------------------------------------------------------
    # API Pública Thread-Safe (pode ser invocada a partir da QThread de visão)
    # -------------------------------------------------------------------------

    def show_keyboard(self) -> None:
        """Solicita exibição thread-safe do teclado virtual."""
        self._sig_set_visible.emit(True)

    def hide_keyboard(self) -> None:
        """Solicita ocultação thread-safe do teclado virtual."""
        self._sig_set_visible.emit(False)

    def set_keyboard_visible(self, visible: bool) -> None:
        """Altera a visibilidade do teclado virtual de forma thread-safe."""
        self._sig_set_visible.emit(bool(visible))

    def update_finger_position(
        self,
        norm_x: float,
        norm_y: float,
        visible: bool = True,
    ) -> None:
        """Atualiza a posição normalizada `[0, 1]²` do indicador sobre o teclado."""
        self._sig_update_finger.emit(float(norm_x), float(norm_y), bool(visible))

    def add_trace_point(self, norm_x: float, norm_y: float) -> None:
        """Adiciona um novo ponto normalizado `[0, 1]²` ao traço contínuo do swipe."""
        self._sig_add_trace_point.emit(float(norm_x), float(norm_y))

    def clear_trace(self) -> None:
        """Limpa o traço atual desenhado sobre o teclado."""
        self._sig_clear_trace.emit()

    def set_suggestions(self, suggestions: list[str]) -> None:
        """Atualiza as até 3 palavras sugeridas exibidas na barra superior."""
        self._sig_set_suggestions.emit(list(suggestions[:3]))

    # -------------------------------------------------------------------------
    # Slots Internos (executados na thread principal da GUI)
    # -------------------------------------------------------------------------

    @pyqtSlot(bool)
    def _on_set_visible(self, visible: bool) -> None:
        if visible:
            self._position_on_bottom_half()
            self.show()
            self.raise_()
        else:
            self._finger_norm = None
            self._hovered_key = None
            self._trace_points.clear()
            self.hide()
        self.update()

    @pyqtSlot(float, float, bool)
    def _on_update_finger(self, norm_x: float, norm_y: float, visible: bool) -> None:
        if not visible:
            self._finger_norm = None
            self._hovered_key = None
        else:
            self._finger_norm = (norm_x, norm_y)
            self._hovered_key = find_nearest_key(norm_x, norm_y)
        self.update()

    @pyqtSlot(float, float)
    def _on_add_trace_point(self, norm_x: float, norm_y: float) -> None:
        self._trace_points.append((norm_x, norm_y))
        self.update()

    @pyqtSlot()
    def _on_clear_trace(self) -> None:
        self._trace_points.clear()
        self.update()

    @pyqtSlot(list)
    def _on_set_suggestions(self, suggestions: list[str]) -> None:
        self._suggestions = [str(w) for w in suggestions[:3]]
        self.update()

    # -------------------------------------------------------------------------
    # Geometria Interna e Renderização
    # -------------------------------------------------------------------------

    def _key_plane_rect(self) -> QRectF:
        """Retorna o sub-retângulo interno correspondente ao plano `[0, 1]²` das teclas."""
        margin = 14.0
        total_w = float(self.width())
        total_h = float(self.height())
        top_offset = total_h * self.SUGGESTION_BAR_RATIO + 6.0
        return QRectF(
            margin,
            top_offset,
            max(total_w - 2.0 * margin, 10.0),
            max(total_h - top_offset - margin, 10.0),
        )

    def _norm_to_widget_point(self, norm_x: float, norm_y: float, plane: QRectF) -> QPointF:
        """Converte coordenadas normalizadas `[0, 1]²` do teclado para pixels do widget."""
        px = plane.left() + norm_x * plane.width()
        py = plane.top() + norm_y * plane.height()
        return QPointF(px, py)

    def paintEvent(self, event) -> None:  # noqa: N802
        """Desenha painel translúcido, barra de 3 sugestões, teclas QWERTY e trilha swipe."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        outer_rect = QRectF(2.0, 2.0, float(self.width() - 4), float(self.height() - 4))

        # 1. Fundo semitransparente arredondado
        painter.setPen(QPen(QColor(90, 210, 240, 140), 1.8))
        painter.setBrush(QColor(16, 20, 28, 195))
        painter.drawRoundedRect(outer_rect, 18.0, 18.0)

        # 2. Barra superior com as 3 palavras sugeridas
        bar_margin = 16.0
        bar_h = max(float(self.height()) * self.SUGGESTION_BAR_RATIO - 12.0, 32.0)
        bar_w = max(float(self.width()) - 2.0 * bar_margin, 30.0)
        slot_gap = 12.0
        slot_w = (bar_w - 2.0 * slot_gap) / 3.0

        suggestion_font = QFont("Segoe UI", 13, QFont.Weight.DemiBold)
        painter.setFont(suggestion_font)

        for idx in range(3):
            slot_x = bar_margin + idx * (slot_w + slot_gap)
            slot_rect = QRectF(slot_x, 10.0, slot_w, bar_h)

            has_word = idx < len(self._suggestions)
            is_primary = idx == 0 and has_word

            if is_primary:
                painter.setPen(QPen(QColor(80, 235, 180, 220), 1.8))
                painter.setBrush(QColor(30, 95, 80, 210))
            else:
                painter.setPen(QPen(QColor(110, 130, 155, 130), 1.2))
                painter.setBrush(QColor(34, 42, 56, 175))

            painter.drawRoundedRect(slot_rect, 10.0, 10.0)

            if has_word:
                label = self._suggestions[idx]
                painter.setPen(QColor(245, 255, 250) if is_primary else QColor(210, 220, 235))
            else:
                label = "Swipe para digitar..." if idx == 1 and not self._suggestions else "—"
                painter.setPen(QColor(130, 145, 165, 160))

            painter.drawText(slot_rect, Qt.AlignmentFlag.AlignCenter, label)

        # 3. Teclas QWERTY A-Z com destaque sob o dedo indicador
        plane = self._key_plane_rect()
        key_w_px = KEY_WIDTH_NORM * plane.width()
        key_h_px = KEY_HEIGHT_NORM * plane.height()

        key_font = QFont("Segoe UI", 15, QFont.Weight.Bold)
        painter.setFont(key_font)

        for key_char, (kx_norm, ky_norm) in QWERTY_LAYOUT.items():
            center_pt = self._norm_to_widget_point(kx_norm, ky_norm, plane)
            key_rect = QRectF(
                center_pt.x() - key_w_px * 0.5,
                center_pt.y() - key_h_px * 0.5,
                key_w_px,
                key_h_px,
            )

            is_hovered = key_char == self._hovered_key
            if is_hovered:
                painter.setPen(QPen(QColor(100, 245, 255, 245), 2.4))
                painter.setBrush(QColor(35, 135, 175, 225))
            else:
                painter.setPen(QPen(QColor(120, 140, 170, 145), 1.3))
                painter.setBrush(QColor(38, 46, 62, 185))

            painter.drawRoundedRect(key_rect, 11.0, 11.0)
            painter.setPen(QColor(255, 255, 255) if is_hovered else QColor(225, 232, 242))
            painter.drawText(key_rect, Qt.AlignmentFlag.AlignCenter, key_char)

        # 4. Linha contínua do traço swipe enquanto a pinça estiver fechada
        if len(self._trace_points) >= 2:
            path = QPainterPath()
            first_pt = self._norm_to_widget_point(
                self._trace_points[0][0],
                self._trace_points[0][1],
                plane,
            )
            path.moveTo(first_pt)
            for nx, ny in self._trace_points[1:]:
                path.lineTo(self._norm_to_widget_point(nx, ny, plane))

            glow_pen = QPen(
                QColor(50, 230, 255, 110),
                11.0,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            core_pen = QPen(
                QColor(140, 255, 220, 240),
                4.2,
                Qt.PenStyle.SolidLine,
                Qt.PenCapStyle.RoundCap,
                Qt.PenJoinStyle.RoundJoin,
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(glow_pen)
            painter.drawPath(path)
            painter.setPen(core_pen)
            painter.drawPath(path)

        # 5. Retículo visual da ponta do indicador sobre o teclado
        if self._finger_norm is not None:
            finger_pt = self._norm_to_widget_point(
                self._finger_norm[0],
                self._finger_norm[1],
                plane,
            )
            is_tracing = len(self._trace_points) > 0
            ring_color = QColor(110, 255, 200, 240) if is_tracing else QColor(100, 220, 255, 215)
            painter.setPen(QPen(QColor(15, 20, 28, 220), 2.0))
            painter.setBrush(ring_color)
            painter.drawEllipse(finger_pt, 8.0, 8.0)

        painter.end()
