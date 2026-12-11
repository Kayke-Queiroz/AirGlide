"""Decodificador geométrico e léxico para digitação contínua (Swipe-to-Type).

Implementa:
- Mapeamento espacial do layout QWERTY em coordenadas normalizadas `[0.0, 1.0]²`
  respeitando o desalinhamento horizontal ergonômico entre as fileiras `Q-P`,
  `A-L` e `Z-M`;
- Normalização interna de palavras acentuadas/cedilha do português para teclas
  base `A-Z`, preservando a grafia original acentuada na saída;
- Reamostragem equidistante por comprimento de arco acumulado (`resample_path`);
- Pré-cálculo dos templates de 32 pontos para todo o vocabulário na inicialização;
- Filtragem espacial rápida por raio `0.18` nos extremos inicial/final seguida
  de Dynamic Time Warping (DTW) vetorizado em NumPy combinado com bônus
  logarítmico de frequência lexical.
"""

from __future__ import annotations

import math
import unicodedata
from pathlib import Path

import numpy as np

QWERTY_ROWS: tuple[str, str, str] = (
    "QWERTYUIOP",
    "ASDFGHJKL",
    "ZXCVBNM",
)

# Geometria normalizada das teclas no plano [0.0, 1.0] x [0.0, 1.0]
KEY_STEP_X: float = 0.090
KEY_WIDTH_NORM: float = 0.080
KEY_HEIGHT_NORM: float = 0.240
ROW_Y_CENTERS: tuple[float, float, float] = (0.20, 0.50, 0.80)
ROW_X_OFFSETS: tuple[float, float, float] = (
    0.095,                  # Fileira Q-P (10 teclas: 0.095 .. 0.905)
    0.095 + 0.5 * KEY_STEP_X,  # Fileira A-L (+0.5 tecla de deslocamento: 0.140 .. 0.860)
    0.095 + 1.0 * KEY_STEP_X,  # Fileira Z-M (+1.0 tecla de deslocamento: 0.185 .. 0.725)
)


def build_qwerty_layout() -> dict[str, tuple[float, float]]:
    """Constrói o mapa `{letra_A_Z: (x_norm, y_norm)}` do teclado QWERTY."""
    layout: dict[str, tuple[float, float]] = {}
    for row_keys, x_start, y_center in zip(QWERTY_ROWS, ROW_X_OFFSETS, ROW_Y_CENTERS):
        for col_idx, char in enumerate(row_keys):
            x_center = round(x_start + col_idx * KEY_STEP_X, 6)
            layout[char] = (x_center, y_center)
    return layout


QWERTY_LAYOUT: dict[str, tuple[float, float]] = build_qwerty_layout()


def normalize_word_to_keys(word: str) -> str:
    """Converte uma palavra em português para sua sequência pura de teclas `A-Z`.

    Remove acentos gráficos e cedilha via decomposição Unicode NFD sem alterar a
    palavra original armazenada no dicionário.

    Args:
        word: Palavra original (ex.: `'coração'`, `'não'`, `'você'`).

    Returns:
        String contendo apenas caracteres `'A'`..`'Z'` (ex.: `'CORACAO'`).
    """
    decomposed = unicodedata.normalize("NFD", word.strip())
    without_accents = "".join(
        ch for ch in decomposed if unicodedata.category(ch) != "Mn"
    )
    return "".join(ch for ch in without_accents.upper() if "A" <= ch <= "Z")


def find_nearest_key(
    norm_x: float,
    norm_y: float,
    max_distance: float = 0.14,
) -> str | None:
    """Identifica a tecla `A-Z` mais próxima de `(norm_x, norm_y)` no teclado.

    Args:
        norm_x: Coordenada X normalizada no plano do teclado.
        norm_y: Coordenada Y normalizada no plano do teclado.
        max_distance: Raio máximo de captura para considerar o dedo sobre uma tecla.

    Returns:
        Letra `'A'`..`'Z'` sob o indicador ou `None` se estiver fora do raio.
    """
    best_key: str | None = None
    best_dist = max_distance
    for key_char, (kx, ky) in QWERTY_LAYOUT.items():
        dist = math.hypot(norm_x - kx, norm_y - ky)
        if dist <= best_dist:
            best_dist = dist
            best_key = key_char
    return best_key


def resample_path(points: np.ndarray, num_points: int = 32) -> np.ndarray:
    """Reamostra uma polilinha 2D em `num_points` equidistantes por comprimento de arco.

    Args:
        points: Array `(N, 2)` com a sequência ordenada de pontos `(x, y)`.
        num_points: Quantidade fixa de pontos na trajetória reamostrada (`32`).

    Returns:
        Array `np.ndarray` `float32` de shape `(num_points, 2)`.

    Raises:
        ValueError: Se `num_points < 1` ou `points` estiver vazio/malformado.
    """
    if num_points < 1:
        raise ValueError("num_points deve ser >= 1.")

    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim != 2 or pts.shape[1] != 2 or pts.shape[0] == 0:
        raise ValueError(f"Esperado array de pontos com shape (N, 2), recebido {pts.shape}.")

    if pts.shape[0] == 1 or num_points == 1:
        return np.repeat(pts[:1], num_points, axis=0).astype(np.float32, copy=False)

    diffs = np.diff(pts, axis=0)
    seg_lengths = np.hypot(diffs[:, 0], diffs[:, 1])

    # Remove pontos consecutivos idênticos para garantir comprimento de arco estritamente crescente
    keep_mask = np.concatenate(([True], seg_lengths > 1e-8))
    unique_pts = pts[keep_mask]
    if unique_pts.shape[0] <= 1:
        return np.repeat(pts[:1], num_points, axis=0).astype(np.float32, copy=False)

    unique_diffs = np.diff(unique_pts, axis=0)
    unique_lengths = np.hypot(unique_diffs[:, 0], unique_diffs[:, 1])
    cum_arc = np.concatenate((np.array([0.0], dtype=np.float32), np.cumsum(unique_lengths, dtype=np.float32)))
    total_length = float(cum_arc[-1])

    if total_length <= 1e-8:
        return np.repeat(unique_pts[:1], num_points, axis=0).astype(np.float32, copy=False)

    target_arc = np.linspace(0.0, total_length, num_points, dtype=np.float32)
    interp_x = np.interp(target_arc, cum_arc, unique_pts[:, 0])
    interp_y = np.interp(target_arc, cum_arc, unique_pts[:, 1])

    return np.column_stack((interp_x, interp_y)).astype(np.float32, copy=False)


def vectorized_dtw_distances(query_path: np.ndarray, candidate_templates: np.ndarray) -> np.ndarray:
    """Calcula a distância DTW média entre `query_path` e `K` templates simultaneamente.

    Toda a matriz de custo local `(K, N, N)` e as transições de programação dinâmica
    são avaliadas de forma vetorizada sobre os `K` candidatos em NumPy.

    Args:
        query_path: Traço do usuário reamostrado com shape `(N, 2)`.
        candidate_templates: Templates filtrados com shape `(K, N, 2)`.

    Returns:
        Vetor `np.ndarray` `float32` de shape `(K,)` com o custo DTW normalizado por `N`.
    """
    num_candidates, seq_len, _ = candidate_templates.shape
    if num_candidates == 0:
        return np.empty((0,), dtype=np.float32)

    # Matriz de distâncias euclidianas par-a-par: shape (K, N, N)
    diffs = candidate_templates[:, :, None, :] - query_path[None, None, :, :]
    local_cost = np.hypot(diffs[..., 0], diffs[..., 1]).astype(np.float32, copy=False)

    dp = np.full((num_candidates, seq_len + 1, seq_len + 1), np.inf, dtype=np.float32)
    dp[:, 0, 0] = 0.0

    for i in range(1, seq_len + 1):
        c_row = local_cost[:, i - 1, :]
        prev_row = dp[:, i - 1, :]
        curr_row = dp[:, i, :]
        for j in range(1, seq_len + 1):
            best_prev = np.minimum(
                np.minimum(prev_row[:, j], curr_row[:, j - 1]),
                prev_row[:, j - 1],
            )
            curr_row[:, j] = c_row[:, j - 1] + best_prev

    return dp[:, seq_len, seq_len] / float(seq_len)


class SwipeDecoder:
    """Decodificador de palavras por arraste contínuo baseado em DTW + frequência."""

    def __init__(
        self,
        dictionary_path: str | Path = "data/dictionary_pt.txt",
        *,
        num_points: int = 32,
        endpoint_radius: float = 0.18,
        frequency_bonus_weight: float = 0.018,
    ) -> None:
        """Carrega o dicionário português e pré-calcula os templates de 32 pontos.

        Args:
            dictionary_path: Caminho do arquivo de palavras ordenadas por frequência.
            num_points: Quantidade de pontos reamostrados por template (`32`).
            endpoint_radius: Raio máximo de tolerância para letras inicial e final (`0.18`).
            frequency_bonus_weight: Peso do bônus logarítmico de frequência da palavra.
        """
        self.dictionary_path = Path(dictionary_path)
        self.num_points = num_points
        self.endpoint_radius = endpoint_radius
        self.frequency_bonus_weight = frequency_bonus_weight

        self.words: list[str] = []
        self.key_sequences: list[str] = []
        self.templates: np.ndarray = np.empty((0, num_points, 2), dtype=np.float32)
        self.start_coords: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.end_coords: np.ndarray = np.empty((0, 2), dtype=np.float32)
        self.freq_bonuses: np.ndarray = np.empty((0,), dtype=np.float32)

        self._load_and_precompute()

    def _load_and_precompute(self) -> None:
        """Lê `dictionary_pt.txt` e constrói tensores NumPy pré-computados."""
        if not self.dictionary_path.exists():
            raise FileNotFoundError(
                f"Arquivo de dicionário não encontrado: '{self.dictionary_path}'."
            )

        words: list[str] = []
        key_seqs: list[str] = []
        templates_list: list[np.ndarray] = []
        starts_list: list[tuple[float, float]] = []
        ends_list: list[tuple[float, float]] = []

        with self.dictionary_path.open("r", encoding="utf-8") as fp:
            for raw_line in fp:
                original_word = raw_line.strip()
                if not original_word:
                    continue

                base_keys = normalize_word_to_keys(original_word)
                if not base_keys:
                    continue

                key_points = np.asarray(
                    [QWERTY_LAYOUT[ch] for ch in base_keys],
                    dtype=np.float32,
                )
                template = resample_path(key_points, num_points=self.num_points)

                words.append(original_word)
                key_seqs.append(base_keys)
                templates_list.append(template)
                starts_list.append(QWERTY_LAYOUT[base_keys[0]])
                ends_list.append(QWERTY_LAYOUT[base_keys[-1]])

        vocab_size = len(words)
        self.words = words
        self.key_sequences = key_seqs

        if vocab_size == 0:
            return

        self.templates = np.stack(templates_list, axis=0).astype(np.float32, copy=False)
        self.start_coords = np.asarray(starts_list, dtype=np.float32)
        self.end_coords = np.asarray(ends_list, dtype=np.float32)

        # Bônus logarítmico decrescente com o ranking de frequência (índice 0 = mais frequente)
        ranks = np.arange(vocab_size, dtype=np.float32)
        log_scores = np.log1p(vocab_size - ranks) / max(float(np.log1p(vocab_size)), 1e-6)
        self.freq_bonuses = (self.frequency_bonus_weight * log_scores).astype(np.float32)

    def decode(
        self,
        raw_points: list[tuple[float, float]],
        top_k: int = 3,
    ) -> list[str]:
        """Decodifica um traço contínuo `(x, y)` nas `top_k` palavras mais prováveis.

        Args:
            raw_points: Lista ordenada de coordenadas normalizadas `(x, y)` em `[0, 1]²`.
            top_k: Quantidade máxima de sugestões retornadas (`3` por padrão).

        Returns:
            Lista das melhores palavras candidatas na grafia original em português.
        """
        if not raw_points or top_k <= 0 or not self.words:
            return []

        raw_array = np.asarray(raw_points, dtype=np.float32)
        query_template = resample_path(raw_array, num_points=self.num_points)

        first_pt = query_template[0]
        last_pt = query_template[-1]

        start_dists = np.hypot(
            self.start_coords[:, 0] - first_pt[0],
            self.start_coords[:, 1] - first_pt[1],
        )
        end_dists = np.hypot(
            self.end_coords[:, 0] - last_pt[0],
            self.end_coords[:, 1] - last_pt[1],
        )

        candidate_indices = np.flatnonzero(
            (start_dists <= self.endpoint_radius) & (end_dists <= self.endpoint_radius)
        )
        if candidate_indices.size == 0:
            return []

        candidate_templates = self.templates[candidate_indices]
        dtw_costs = vectorized_dtw_distances(query_template, candidate_templates)

        # Menor score é melhor: custo geométrico DTW menos bônus logarítmico de frequência
        combined_scores = dtw_costs - self.freq_bonuses[candidate_indices]
        sorted_order = np.argsort(combined_scores)

        results: list[str] = []
        for rank_idx in sorted_order[:top_k]:
            word_idx = int(candidate_indices[int(rank_idx)])
            results.append(self.words[word_idx])

        return results
