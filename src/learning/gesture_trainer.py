"""Gerenciador de aprendizado dinâmico e classificação KNN de gestos customizados.

Responsável por:
- Ler e persistir amostras rotuladas de 63 features invariantes em `data/gestures.csv`;
- Adicionar novas amostras em tempo real via `record_sample`;
- Treinar e serializar automaticamente um `KNeighborsClassifier` ponderado pela
  distância euclidiana em `data/knn_model.joblib`;
- Inferir rótulos de gestos com filtragem por limiar de confiança (`predict`).
"""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
from sklearn.neighbors import KNeighborsClassifier

from src.vision.normalizer import FEATURE_VECTOR_SIZE

CSV_HEADER: list[str] = ["label", *[f"f{i}" for i in range(FEATURE_VECTOR_SIZE)]]


class DynamicGestureManager:
    """Gerencia o dataset incremental de gestos e o classificador KNN."""

    def __init__(
        self,
        csv_path: str | Path = "data/gestures.csv",
        model_path: str | Path = "data/knn_model.joblib",
        *,
        n_neighbors: int = 5,
    ) -> None:
        """Inicializa o gerenciador carregando amostras e modelo existentes.

        Args:
            csv_path: Caminho do arquivo CSV de amostras (`label` + 63 features).
            model_path: Caminho de persistência do modelo KNN treinado (`.joblib`).
            n_neighbors: Número padrão de vizinhos para o `KNeighborsClassifier`.
        """
        self.csv_path = Path(csv_path)
        self.model_path = Path(model_path)
        self.n_neighbors = n_neighbors

        self._labels: list[str] = []
        self._features: list[np.ndarray] = []
        self._model: Optional[KNeighborsClassifier] = None

        self._load_dataset()
        self._load_or_sync_model()

    @property
    def num_samples(self) -> int:
        """Quantidade total de amostras válidas carregadas no dataset."""
        return len(self._labels)

    @property
    def classes(self) -> list[str]:
        """Lista ordenada das classes distintas presentes no dataset."""
        return sorted(set(self._labels))

    @property
    def is_trained(self) -> bool:
        """Indica se há um modelo KNN ativo com ao menos 2 classes distintas."""
        return self._model is not None and len(self.classes) >= 2

    @staticmethod
    def _validate_feature_vector(feature_vector: np.ndarray) -> np.ndarray:
        """Valida e converte o vetor de entrada para shape `(63,)` `float32`."""
        vec = np.asarray(feature_vector, dtype=np.float32).reshape(-1)
        if vec.shape[0] != FEATURE_VECTOR_SIZE:
            raise ValueError(
                f"Esperado vetor com {FEATURE_VECTOR_SIZE} features, recebido {vec.shape[0]}."
            )
        if not np.all(np.isfinite(vec)):
            raise ValueError("O vetor de features contém valores NaN ou infinitos.")
        return vec

    def _ensure_csv_initialized(self) -> None:
        """Garante a existência do diretório pai e do cabeçalho do `gestures.csv`."""
        self.csv_path.parent.mkdir(parents=True, exist_ok=True)
        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            with self.csv_path.open("w", newline="", encoding="utf-8") as fp:
                writer = csv.writer(fp)
                writer.writerow(CSV_HEADER)

    def _load_dataset(self) -> None:
        """Carrega todas as amostras existentes em `data/gestures.csv`."""
        self._labels.clear()
        self._features.clear()

        if not self.csv_path.exists() or self.csv_path.stat().st_size == 0:
            return

        with self.csv_path.open("r", newline="", encoding="utf-8") as fp:
            reader = csv.reader(fp)
            for row_idx, row in enumerate(reader):
                if not row:
                    continue
                if row_idx == 0 and row[0].strip().lower() == "label":
                    continue
                if len(row) != FEATURE_VECTOR_SIZE + 1:
                    continue

                label = row[0].strip()
                if not label:
                    continue

                try:
                    vec = np.asarray([float(v) for v in row[1:]], dtype=np.float32)
                except ValueError:
                    continue

                if np.all(np.isfinite(vec)):
                    self._labels.append(label)
                    self._features.append(vec)

    def _load_or_sync_model(self) -> None:
        """Carrega `knn_model.joblib` se consistente com o CSV, ou retreina."""
        if len(self.classes) < 2 or self.num_samples < 2:
            self._model = None
            return

        if self.model_path.exists():
            try:
                loaded = joblib.load(self.model_path)
                if (
                    isinstance(loaded, KNeighborsClassifier)
                    and getattr(loaded, "_fit_X", None) is not None
                    and len(loaded._fit_X) == self.num_samples
                ):
                    self._model = loaded
                    return
            except Exception:
                pass

        self.train_model()

    def train_model(self) -> bool:
        """Treina o `KNeighborsClassifier` com o dataset atual e salva via `joblib`.

        O treinamento requer ao menos 2 classes distintas no dataset. Quando o
        total de amostras é maior ou igual a `self.n_neighbors` (`5`), utiliza
        exatamente `n_neighbors=5`; para conjuntos menores em fase inicial, ajusta
        `n_neighbors` ao total disponível para evitar erro no `predict_proba`.

        Returns:
            `True` se o modelo foi treinado e persistido, `False` se ainda houver
            menos de 2 classes no dataset.
        """
        if len(self.classes) < 2 or self.num_samples < 2:
            self._model = None
            return False

        x_matrix = np.vstack(self._features).astype(np.float32, copy=False)
        y_array = np.asarray(self._labels, dtype=str)

        effective_neighbors = min(self.n_neighbors, len(y_array))
        knn = KNeighborsClassifier(
            n_neighbors=effective_neighbors,
            weights="distance",
            metric="euclidean",
        )
        knn.fit(x_matrix, y_array)

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(knn, self.model_path)
        self._model = knn
        return True

    def record_sample(
        self,
        label: str,
        feature_vector: np.ndarray,
        *,
        retrain: bool = True,
    ) -> None:
        """Adiciona uma nova amostra ao CSV em tempo real e atualiza o modelo KNN.

        Args:
            label: Nome identificador do gesto (ex.: `'print_tela'`).
            feature_vector: Vetor `np.ndarray` de 63 features normalizadas.
            retrain: Se `True` (padrão), retreina e persiste o KNN imediatamente.
        """
        clean_label = label.strip()
        if not clean_label:
            raise ValueError("O rótulo do gesto não pode ser vazio.")

        vec = self._validate_feature_vector(feature_vector)
        self._ensure_csv_initialized()

        with self.csv_path.open("a", newline="", encoding="utf-8") as fp:
            writer = csv.writer(fp)
            writer.writerow([clean_label, *[f"{val:.7f}" for val in vec]])

        self._labels.append(clean_label)
        self._features.append(vec.copy())

        if retrain:
            self.train_model()

    def record_batch(self, label: str, feature_vectors: list[np.ndarray]) -> bool:
        """Persiste um lote de amostras (ex.: 60 frames) e treina o KNN ao final.

        Args:
            label: Nome identificador do gesto gravado.
            feature_vectors: Lista de vetores de 63 features capturados.

        Returns:
            `True` se o modelo KNN foi treinado/atualizado (2+ classes presentes).
        """
        if not feature_vectors:
            return self.is_trained

        for vec in feature_vectors[:-1]:
            self.record_sample(label, vec, retrain=False)
        self.record_sample(label, feature_vectors[-1], retrain=True)
        return self.is_trained

    def predict_with_confidence(
        self,
        feature_vector: np.ndarray,
        confidence_threshold: float = 0.85,
    ) -> tuple[Optional[str], float]:
        """Prediz a classe do gesto e retorna `(label_ou_none, confianca_maxima)`.

        Args:
            feature_vector: Vetor de 63 features extraído de `HandFrameData`.
            confidence_threshold: Confiança mínima exigida (`0.85` por padrão).

        Returns:
            Tupla `(label, confidence)`. Retorna `(None, confidence)` se o dataset
            tiver menos de 2 classes ou se `confidence < confidence_threshold`.
        """
        if not self.is_trained or self._model is None:
            return None, 0.0

        vec = self._validate_feature_vector(feature_vector).reshape(1, FEATURE_VECTOR_SIZE)
        probabilities = self._model.predict_proba(vec)[0]
        best_index = int(np.argmax(probabilities))
        max_confidence = float(probabilities[best_index])

        if max_confidence < confidence_threshold:
            return None, max_confidence

        predicted_label = str(self._model.classes_[best_index])
        return predicted_label, max_confidence

    def predict(
        self,
        feature_vector: np.ndarray,
        confidence_threshold: float = 0.85,
    ) -> Optional[str]:
        """Classifica um vetor de 63 features aplicando corte por confiança.

        Args:
            feature_vector: Vetor `np.ndarray` de 63 features normalizadas.
            confidence_threshold: Limiar mínimo de probabilidade ponderada (`0.85`).

        Returns:
            Nome do gesto predito ou `None` caso haja menos de 2 classes treinadas
            ou a confiança máxima seja inferior a `confidence_threshold`.
        """
        label, _ = self.predict_with_confidence(
            feature_vector,
            confidence_threshold=confidence_threshold,
        )
        return label
