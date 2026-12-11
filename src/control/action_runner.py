"""Executor de comandos customizáveis, atalhos e teclas multimídia no Windows.

Consome predições do `DynamicGestureManager`, exigindo confirmação temporal por
**6 frames consecutivos** da mesma classe antes do disparo e respeitando o
`cooldown` individual configurado para cada gesto em `config/bindings.json`.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Protocol

from pynput.keyboard import Controller as KeyboardController, Key, KeyCode


class KeyboardBackend(Protocol):
    """Protocolo de desacoplamento para controlador de teclado (`pynput`)."""

    def press(self, key: Key | KeyCode | str) -> None: ...

    def release(self, key: Key | KeyCode | str) -> None: ...


# Mapeamento de nomes amigáveis em JSON/CLI para membros de pynput.keyboard.Key
_SPECIAL_KEYS: dict[str, Key] = {
    "win": Key.cmd,
    "windows": Key.cmd,
    "super": Key.cmd,
    "cmd": Key.cmd,
    "ctrl": Key.ctrl,
    "control": Key.ctrl,
    "ctrl_l": Key.ctrl_l,
    "ctrl_r": Key.ctrl_r,
    "shift": Key.shift,
    "shift_l": Key.shift_l,
    "shift_r": Key.shift_r,
    "alt": Key.alt,
    "alt_l": Key.alt_l,
    "alt_r": Key.alt_r,
    "altgr": Key.alt_gr,
    "alt_gr": Key.alt_gr,
    "tab": Key.tab,
    "enter": Key.enter,
    "return": Key.enter,
    "esc": Key.esc,
    "escape": Key.esc,
    "space": Key.space,
    "espaco": Key.space,
    "backspace": Key.backspace,
    "delete": Key.delete,
    "del": Key.delete,
    "insert": Key.insert,
    "home": Key.home,
    "end": Key.end,
    "pageup": Key.page_up,
    "page_up": Key.page_up,
    "pagedown": Key.page_down,
    "page_down": Key.page_down,
    "up": Key.up,
    "down": Key.down,
    "left": Key.left,
    "right": Key.right,
    "capslock": Key.caps_lock,
    "caps_lock": Key.caps_lock,
}

# Adiciona teclas de função F1..F20 dinamicamente
for _fn_idx in range(1, 21):
    _fn_name = f"f{_fn_idx}"
    if hasattr(Key, _fn_name):
        _SPECIAL_KEYS[_fn_name] = getattr(Key, _fn_name)

if hasattr(Key, "print_screen"):
    _SPECIAL_KEYS["print_screen"] = getattr(Key, "print_screen")
    _SPECIAL_KEYS["prtsc"] = getattr(Key, "print_screen")

_MEDIA_ACTIONS: dict[str, Key] = {
    "volume_up": Key.media_volume_up,
    "volume_down": Key.media_volume_down,
    "volume_mute": Key.media_volume_mute,
    "mute": Key.media_volume_mute,
    "play_pause": Key.media_play_pause,
    "next": Key.media_next,
    "next_track": Key.media_next,
    "previous": Key.media_previous,
    "prev_track": Key.media_previous,
}


@dataclass(frozen=True, slots=True)
class TriggeredAction:
    """Representa um comando efetivamente acionado pelo `ActionRunner`.

    Attributes:
        gesture_label: Nome do gesto que disparou o comando.
        action_type: Categoria do comando (`'hotkey'`, `'media'` ou `'mode_switch'`).
        summary: Descrição curta para exibição no HUD de depuração.
        active_mode: Modo operacional resultante (ex.: `'CURSOR'` ou `'KEYBOARD'`).
    """

    gesture_label: str
    action_type: str
    summary: str
    active_mode: str


class ActionRunner:
    """Despacha atalhos, mídia e trocas de modo com confirmação de 6 frames e cooldown."""

    def __init__(
        self,
        bindings_path: str | Path = "config/bindings.json",
        *,
        keyboard_controller: Optional[KeyboardBackend] = None,
        required_consecutive_frames: int = 6,
        on_mode_switch: Optional[Callable[[str], None]] = None,
    ) -> None:
        """Inicializa o executor carregando os vínculos de `config/bindings.json`.

        Args:
            bindings_path: Caminho para o arquivo JSON de configuração de comandos.
            keyboard_controller: Controlador opcional compatível com `pynput.keyboard.Controller`.
            required_consecutive_frames: Contagem mínima de frames idênticos (`6` por padrão).
            on_mode_switch: Callback opcional invocado em comandos `mode_switch`.
        """
        if required_consecutive_frames < 1:
            raise ValueError("required_consecutive_frames deve ser >= 1.")

        self.bindings_path = Path(bindings_path)
        self.required_consecutive_frames = required_consecutive_frames
        self.on_mode_switch = on_mode_switch
        self._keyboard: KeyboardBackend = (
            keyboard_controller if keyboard_controller is not None else KeyboardController()
        )

        self.bindings: dict[str, dict[str, Any]] = {}
        self.current_mode: str = "CURSOR"

        self._streak_label: Optional[str] = None
        self._streak_count: int = 0
        self._last_trigger_times: dict[str, float] = {}

        self.load_bindings()

    @property
    def streak_info(self) -> tuple[Optional[str], int]:
        """Retorna `(gesto_em_acumulacao, contagem_consecutiva_atual)`."""
        return self._streak_label, self._streak_count

    def load_bindings(self) -> dict[str, dict[str, Any]]:
        """Lê e atualiza o dicionário de comandos a partir de `config/bindings.json`."""
        if not self.bindings_path.exists():
            self.bindings = {}
            return self.bindings

        with self.bindings_path.open("r", encoding="utf-8") as fp:
            raw_data = json.load(fp)

        if not isinstance(raw_data, dict):
            raise ValueError("O arquivo bindings.json deve conter um objeto JSON na raiz.")

        self.bindings = {
            str(label): dict(spec)
            for label, spec in raw_data.items()
            if isinstance(spec, dict)
        }
        return self.bindings

    def save_bindings(self) -> None:
        """Persiste o dicionário `self.bindings` em `config/bindings.json`."""
        self.bindings_path.parent.mkdir(parents=True, exist_ok=True)
        with self.bindings_path.open("w", encoding="utf-8") as fp:
            json.dump(self.bindings, fp, indent=2, ensure_ascii=False)
            fp.write("\n")

    @staticmethod
    def parse_shortcut_expression(
        expression: str,
        *,
        default_cooldown: float = 1.0,
    ) -> dict[str, Any]:
        """Converte uma expressão textual do usuário (ex.: `'ctrl+c'`) em spec de binding.

        Suporta:
        - Combinações de teclas separadas por `+` (ex.: `'ctrl+c'`, `'win+shift+s'`);
        - Ações de mídia (ex.: `'volume_up'`, `'media:play_pause'`);
        - Troca de modo (ex.: `'mode:KEYBOARD'`, `'keyboard'`).

        Args:
            expression: Texto informado pelo usuário no modo de gravação.
            default_cooldown: Tempo de espera padrão em segundos.

        Returns:
            Dicionário estruturado compatível com `config/bindings.json`.
        """
        cleaned = expression.strip()
        if not cleaned:
            raise ValueError("A expressão de atalho não pode ser vazia.")

        lower = cleaned.lower()

        if lower.startswith("mode:"):
            target = cleaned.split(":", 1)[1].strip().upper() or "KEYBOARD"
            return {"type": "mode_switch", "target": target, "cooldown": default_cooldown}

        if lower in ("keyboard", "alternar_teclado"):
            return {"type": "mode_switch", "target": "KEYBOARD", "cooldown": default_cooldown}

        media_token = lower.split(":", 1)[1].strip() if lower.startswith("media:") else lower
        if media_token in _MEDIA_ACTIONS:
            return {"type": "media", "action": media_token, "cooldown": 0.25}

        keys = [part.strip().lower() for part in lower.split("+") if part.strip()]
        if not keys:
            raise ValueError(f"Atalho inválido: '{expression}'.")

        # Valida antecipadamente todas as teclas informadas
        for key_token in keys:
            ActionRunner.resolve_key(key_token)

        return {
            "type": "hotkey",
            "keys": keys,
            "cooldown": default_cooldown,
        }

    def register_shortcut(
        self,
        gesture_label: str,
        shortcut_expression: str,
        *,
        cooldown: float = 1.0,
    ) -> dict[str, Any]:
        """Registra ou atualiza um gesto em `self.bindings` e salva em `bindings.json`.

        Args:
            gesture_label: Nome do gesto gravado.
            shortcut_expression: Atalho informado pelo usuário (ex.: `'ctrl+c'`).
            cooldown: Cooldown padrão para novos atalhos de teclado.

        Returns:
            Configuração estruturada salva para o gesto.
        """
        clean_label = gesture_label.strip()
        if not clean_label:
            raise ValueError("O nome do gesto não pode ser vazio.")

        spec = self.parse_shortcut_expression(shortcut_expression, default_cooldown=cooldown)
        self.bindings[clean_label] = spec
        self.save_bindings()
        return spec

    @staticmethod
    def resolve_key(token: str) -> Key | KeyCode:
        """Traduz o nome textual de uma tecla em `Key` ou `KeyCode` do `pynput`.

        Args:
            token: Identificador da tecla (ex.: `'win'`, `'ctrl'`, `'s'`, `'f5'`).

        Returns:
            Objeto `Key` ou `KeyCode` correspondente.
        """
        normalized = token.strip().lower()
        if normalized in _SPECIAL_KEYS:
            return _SPECIAL_KEYS[normalized]
        if normalized in _MEDIA_ACTIONS:
            return _MEDIA_ACTIONS[normalized]
        if len(normalized) == 1:
            return KeyCode.from_char(normalized)
        raise ValueError(f"Tecla desconhecida em binding: '{token}'.")

    def reset_streak(self) -> None:
        """Zera o contador de frames consecutivos acumulados."""
        self._streak_label = None
        self._streak_count = 0

    def _execute_spec(self, gesture_label: str, spec: dict[str, Any]) -> TriggeredAction:
        """Dispara fisicamente o comando descrito em `spec`."""
        action_type = str(spec.get("type", "")).strip().lower()

        if action_type == "hotkey":
            raw_keys = spec.get("keys", [])
            if not isinstance(raw_keys, list) or not raw_keys:
                raise ValueError(f"Binding '{gesture_label}' do tipo hotkey sem lista 'keys'.")

            resolved_keys = [self.resolve_key(str(k)) for k in raw_keys]
            pressed: list[Key | KeyCode] = []
            try:
                for key_obj in resolved_keys:
                    self._keyboard.press(key_obj)
                    pressed.append(key_obj)
            finally:
                for key_obj in reversed(pressed):
                    self._keyboard.release(key_obj)

            combo_str = "+".join(str(k).upper() for k in raw_keys)
            return TriggeredAction(
                gesture_label=gesture_label,
                action_type="hotkey",
                summary=f"{gesture_label} -> {combo_str}",
                active_mode=self.current_mode,
            )

        if action_type == "media":
            media_name = str(spec.get("action", "")).strip().lower()
            if media_name not in _MEDIA_ACTIONS:
                raise ValueError(f"Ação multimídia inválida '{media_name}' em '{gesture_label}'.")

            media_key = _MEDIA_ACTIONS[media_name]
            self._keyboard.press(media_key)
            self._keyboard.release(media_key)
            return TriggeredAction(
                gesture_label=gesture_label,
                action_type="media",
                summary=f"{gesture_label} -> {media_name.upper()}",
                active_mode=self.current_mode,
            )

        if action_type == "mode_switch":
            target = str(spec.get("target", "KEYBOARD")).strip().upper()
            # Alterna de volta para CURSOR se o modo alvo já estiver ativo
            self.current_mode = "CURSOR" if self.current_mode == target else target
            if self.on_mode_switch is not None:
                self.on_mode_switch(self.current_mode)

            return TriggeredAction(
                gesture_label=gesture_label,
                action_type="mode_switch",
                summary=f"MODO -> {self.current_mode}",
                active_mode=self.current_mode,
            )

        raise ValueError(f"Tipo de ação não suportado '{action_type}' em '{gesture_label}'.")

    def update(
        self,
        predicted_label: Optional[str],
        timestamp: Optional[float] = None,
    ) -> Optional[TriggeredAction]:
        """Processa a predição do frame atual aplicando filtro de 6 frames e cooldown.

        Args:
            predicted_label: Rótulo retornado por `DynamicGestureManager.predict` ou `None`.
            timestamp: Instante monotônico atual em segundos (`time.perf_counter()`).

        Returns:
            `TriggeredAction` caso o comando tenha sido disparado neste frame, ou `None`.
        """
        now = time.perf_counter() if timestamp is None else timestamp

        if predicted_label is None or predicted_label not in self.bindings:
            self.reset_streak()
            return None

        if predicted_label == self._streak_label:
            self._streak_count += 1
        else:
            self._streak_label = predicted_label
            self._streak_count = 1

        if self._streak_count < self.required_consecutive_frames:
            return None

        spec = self.bindings[predicted_label]
        cooldown = max(float(spec.get("cooldown", 1.0)), 0.0)
        last_time = self._last_trigger_times.get(predicted_label, -1e9)

        if (now - last_time) < cooldown:
            return None

        result = self._execute_spec(predicted_label, spec)
        self._last_trigger_times[predicted_label] = now
        return result
