"""
data_utils.py — Utilidades de datos para DisCoCirc.

Carga de datasets (MC desde SASQuaTCh, IMDb desde HuggingFace),
entrenamiento de Word2Vec, tokenizacion y utilidades para circuitos lambeq.

IMPORTANTE: No importa lambeq directamente. Las funciones que trabajan con
circuitos lambeq usan Any para type hints o importan solo para type checking.
"""

from __future__ import annotations

import os
import re
from typing import Optional, Any

import numpy as np
from gensim.models import Word2Vec
from gensim.models.callbacks import CallbackAny2Vec


# ──────────────────────────────────────────────
#  Carga de datasets
# ──────────────────────────────────────────────


def _parse_mc_file(path: str) -> list[tuple[int, str]]:
    """Parsea un archivo MC en formato ``label texto`` (sin punto final).

    Args:
        path: Ruta al archivo .txt.

    Returns:
        Lista de ``(label, texto)``.
    """
    items: list[tuple[int, str]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            # Formato: "1 man bakes tasty lunch . he used to be ..."
            # El primer caracter es el label (0 o 1), seguido de espacio y el texto
            if len(line) > 1 and line[0] in ("0", "1") and line[1] == " ":
                label = int(line[0])
                text = line[2:].strip()
                items.append((label, text))
    return items


def load_mc(data_dir: str) -> tuple[list[tuple[int, str]], ...]:
    """Carga los tres splits del dataset MC desde SASQuaTCh/datasets/mc/.

    Args:
        data_dir: Directorio que contiene mc_train.txt, mc_dev.txt, mc_test.txt.

    Returns:
        ``(train_items, dev_items, test_items)``, cada uno como
        ``list[(label, text)]``.
    """
    train = _parse_mc_file(os.path.join(data_dir, "mc_train.txt"))
    dev = _parse_mc_file(os.path.join(data_dir, "mc_dev.txt"))
    test = _parse_mc_file(os.path.join(data_dir, "mc_test.txt"))
    return train, dev, test


def load_imdb(
    data_dir: str,
    subsample: Optional[int] = None,
    dev_split: float = 0.15,
    seed: int = 42,
) -> tuple[list[tuple[int, str]], list[tuple[int, str]], list[tuple[int, str]]]:
    """Carga el dataset IMDb desde HuggingFace Datasets.

    Args:
        data_dir: Directorio donde cachear el dataset.
        subsample: Si se especifica, usa solo N muestras de train.
        dev_split: Fraccion de train para validation.
        seed: Semilla para el split reproducible.

    Returns:
        ``(train_items, dev_items, test_items)``.
    """
    try:
        from datasets import load_dataset as hf_load_dataset
    except ImportError:
        raise ImportError(
            "Se necesita 'datasets' para cargar IMDb. "
            "Instalalo con: pip install datasets"
        )

    print("Cargando IMDb desde HuggingFace...")
    dataset = hf_load_dataset("imdb", cache_dir=data_dir)

    # Test set ya viene separado
    test_raw = dataset["test"]
    test_items = [(sample["label"], sample["text"]) for sample in test_raw]

    # Train set: separar train/dev
    train_raw = dataset["train"]
    all_train = [(sample["label"], sample["text"]) for sample in train_raw]

    if subsample is not None:
        rng = np.random.default_rng(seed)
        indices = rng.choice(len(all_train), size=subsample, replace=False)
        all_train = [all_train[i] for i in indices]

    # Split train/dev
    n_dev = int(len(all_train) * dev_split)
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(all_train))
    dev_indices = perm[:n_dev]
    train_indices = perm[n_dev:]

    train_items = [all_train[i] for i in train_indices]
    dev_items = [all_train[i] for i in dev_indices]

    return train_items, dev_items, test_items


# ──────────────────────────────────────────────
#  Tokenizacion
# ──────────────────────────────────────────────


def tokenize(text: str) -> list[str]:
    """Tokeniza un texto: minusculas, split por espacios/puntuacion simple.

    Para MC (vocabulario muy pequeno) esto es suficiente.
    Para IMDb se puede cambiar a ``nltk.word_tokenize`` si es necesario.

    Args:
        text: Texto de entrada.

    Returns:
        Lista de tokens.
    """
    text = text.lower()
    # Reemplazar puntuacion comun por espacios
    text = re.sub(r"[^\w\s]", " ", text)
    tokens = text.split()
    return [t for t in tokens if t]


# ──────────────────────────────────────────────
#  Word2Vec
# ──────────────────────────────────────────────


class _EpochLogger(CallbackAny2Vec):
    """Callback para logging durante el entrenamiento de Word2Vec."""

    def __init__(self) -> None:
        self.epoch = 0

    def on_epoch_end(self, model: Word2Vec) -> None:
        self.epoch += 1
        if self.epoch % 10 == 0 or self.epoch == 1:
            print(f"  Word2Vec epoch {self.epoch}")


def train_word2vec(
    sentences: list[list[str]],
    vector_size: int = 4,
    path: Optional[str] = None,
) -> Word2Vec:
    """Entrena un modelo Word2Vec CBOW.

    Args:
        sentences: Lista de oraciones tokenizadas.
        vector_size: Dimension del embedding.
        path: Si se especifica, guarda el modelo en esta ruta.

    Returns:
        Modelo Word2Vec entrenado.
    """
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=3,
        min_count=1,
        sg=0,                # CBOW
        workers=4,
        epochs=100,
        seed=42,
        callbacks=[_EpochLogger()],
    )
    if path:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        model.save(path)
        print(f"Word2Vec guardado en: {path}")
    return model


def load_word2vec(path: str) -> Word2Vec:
    """Carga un modelo Word2Vec guardado.

    Args:
        path: Ruta al archivo del modelo.

    Returns:
        Modelo Word2Vec cargado.
    """
    return Word2Vec.load(path)


# ──────────────────────────────────────────────
#  Utilidades para DisCoCirc
# ──────────────────────────────────────────────


def compute_token_statistics(
    items: list[tuple[int, str]],
    mode: str = "max",
) -> tuple[int, dict]:
    """Calcula estadisticas de tokens de un conjunto de items.

    Args:
        items: Lista de ``(label, text)``.
        mode:
            - ``'max'``:  usa el maximo de tokens entre todos los items.
            - ``'mean'``: usa la media de tokens (redondeada al alza).

    Returns:
        ``(max_tokens_raw, stats_dict)`` donde ``stats_dict`` contiene
        las estadisticas detalladas: max, min, mean, median, std, n_reviews
        y mode.
    """
    token_counts = np.array([len(tokenize(text)) for _, text in items])
    stats: dict = {
        "max": int(token_counts.max()),
        "min": int(token_counts.min()),
        "mean": float(token_counts.mean()),
        "median": float(np.median(token_counts)),
        "std": float(token_counts.std()),
        "n_reviews": len(items),
    }

    if mode == "max":
        raw = stats["max"]
    elif mode == "mean":
        raw = int(np.ceil(stats["mean"]))
    else:
        raise ValueError(f"Modo desconocido: '{mode}'. Opciones: 'max', 'mean'.")

    stats["mode"] = mode
    stats["max_tokens_raw"] = raw

    return raw, stats


def n_qubits(circ: Any) -> int:
    """Calcula el numero de qubits (anchura maxima) de un circuito lambeq.

    Args:
        circ: Circuito lambeq.

    Returns:
        Numero de qubits del circuito.
    """
    widths = [
        max(len(layer.dom), len(layer.cod))
        for layer in circ.layers
        if hasattr(layer, "dom") and hasattr(layer, "cod")
    ]
    return max(widths) if widths else max(len(circ.dom), len(circ.cod))


def filter_by_qubits(
    data: list[tuple[Any, Any]],
    max_q: Optional[int],
    label: str = "",
) -> list[tuple[Any, Any]]:
    """Descarta circuitos con mas de max_q qubits.

    Args:
        data: Lista de ``(circuito, label)``.
        max_q: Numero maximo de qubits permitido. Si es None, no filtra.
        label: Etiqueta para logging (ej. 'train', 'test').

    Returns:
        Lista filtrada de ``(circuito, label)``.
    """
    if max_q is None:
        return data
    n_pre = len(data)
    data = [(c, l) for c, l in data if n_qubits(c) <= max_q]
    dropped = n_pre - len(data)
    if dropped:
        print(
            f"  [filter_by_qubits] Descartados {dropped} {label} circuitos "
            f"con >{max_q} qubits"
        )
    return data
