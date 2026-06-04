"""
Utilidades: metricas, plotting, logging y guardado de resultados para DisCoCirc.
"""

from __future__ import annotations

import json
import os
from datetime import datetime
from typing import Any, Optional

import matplotlib
matplotlib.use("Agg")  # non-interactive backend
import matplotlib.pyplot as plt
import numpy as np
import torch


# ──────────────────────────────────────────────
#  Metricas
# ──────────────────────────────────────────────


def accuracy(y_hat: torch.Tensor, y) -> float:
    """Calcula la accuracy binaria para clasificacion de 2 clases.

    En DisCoCirc, ``y_hat`` tiene shape (B, 2) (probabilidades de 2 clases)
    e ``y`` es una lista de one-hot labels o un tensor (B, 2).

    Args:
        y_hat: Predicciones del modelo, shape (B, 2).
        y: Etiquetas verdaderas (lista de one-hot o tensor (B, 2)).

    Returns:
        Accuracy como fraccion entre 0 y 1.
    """
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y)
    preds = torch.argmax(y_hat, dim=1)
    targets = torch.argmax(y, dim=1)
    return (preds == targets).float().mean().item()


def binary_cross_entropy(y_hat: torch.Tensor, y) -> torch.Tensor:
    """Binary Cross-Entropy Loss para clasificacion de 2 clases.

    Args:
        y_hat: Predicciones, shape (B, 2).
        y: Etiquetas one-hot (lista o tensor), shape (B, 2).

    Returns:
        Perdida BCE media.
    """
    if not isinstance(y, torch.Tensor):
        y = torch.as_tensor(y, dtype=torch.float)
    return torch.nn.functional.binary_cross_entropy(
        y_hat, y.to(dtype=torch.float)
    )


# ──────────────────────────────────────────────
#  Metricas de circuito (estilo DisCoCirc)
# ──────────────────────────────────────────────


def circuit_metrics_stats(
    train_circs: list,
    dev_circs: list,
    test_circs: list,
) -> dict:
    """Calcula estadisticas agregadas de qubits para train/dev/test.

    Usa la funcion ``n_qubits`` de data_utils para calcular el numero de
    qubits de cada circuito lambeq.

    Args:
        train_circs: Lista de circuitos de entrenamiento.
        dev_circs: Lista de circuitos de validacion.
        test_circs: Lista de circuitos de test.

    Returns:
        Diccionario con estadisticas de qubits por split.
    """
    from data_utils import n_qubits

    def _stats(circs: list) -> dict:
        if not circs:
            return {"min": 0, "max": 0, "mean": 0.0, "median": 0.0}
        qs = np.array([n_qubits(c) for c in circs])
        return {
            "min": int(qs.min()),
            "max": int(qs.max()),
            "mean": float(np.mean(qs)),
            "median": float(np.median(qs)),
        }

    return {
        "train": _stats(train_circs),
        "dev": _stats(dev_circs),
        "test": _stats(test_circs),
    }


def save_circuit_metrics(
    metrics_dict: dict,
    dataset: str,
    n_train: int,
    n_dev: int,
    n_test: int,
    results_dir: str,
) -> str:
    """Guarda las metricas de circuitos en un archivo JSON.

    Args:
        metrics_dict: Diccionario con estadisticas de qubits por split.
        dataset: Nombre del dataset.
        n_train: Numero de muestras de entrenamiento.
        n_dev: Numero de muestras de validacion.
        n_test: Numero de muestras de test.
        results_dir: Directorio de resultados.

    Returns:
        Ruta al archivo guardado.
    """
    report = {
        "dataset": dataset,
        "circuit_metrics": metrics_dict,
        "dataset_stats": {
            "n_train": n_train,
            "n_dev": n_dev,
            "n_test": n_test,
            "n_total": n_train + n_dev + n_test,
        },
    }

    path = os.path.join(results_dir, "circuit_metrics.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 60)
    print("Metricas de circuitos DisCoCirc")
    print("=" * 60)
    for split_name in ("train", "dev", "test"):
        s = metrics_dict.get(split_name, {})
        print(f"  {split_name:>5s} qubits: min={s.get('min', 0)}, "
              f"max={s.get('max', 0)}, "
              f"mean={s.get('mean', 0.0):.1f}, "
              f"median={s.get('median', 0.0):.0f}")
    print(f"  Dataset:              {dataset}")
    print(f"  Muestras train/dev/test: {n_train}/{n_dev}/{n_test}")
    print(f"Metricas guardadas en: {path}")
    print("=" * 60)

    return path


# ──────────────────────────────────────────────
#  Logging y resultados
# ──────────────────────────────────────────────


def build_run_tag(dataset: str, config_summary: str = "") -> str:
    """Construye un tag unico para la ejecucion.

    Args:
        dataset: Nombre del dataset.
        config_summary: Resumen de configuracion (opcional).

    Returns:
        Tag con formato ``YYYYMMDD_HHMMSS_dataset[_config]``.
    """
    now = datetime.now().strftime("%Y%m%d_%H%M%S")
    tag = f"{now}_{dataset}"
    if config_summary:
        tag += f"_{config_summary}"
    return tag


def save_training_log(history: dict, results_dir: str) -> str:
    """Guarda el historial de entrenamiento como JSON.

    Args:
        history: Diccionario con listas de perdidas y accuracies.
        results_dir: Directorio de resultados.

    Returns:
        Ruta al archivo guardado.
    """
    path = os.path.join(results_dir, "training_log.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(history, f, indent=2, ensure_ascii=False)
    print(f"Training log guardado en: {path}")
    return path


def plot_curves(
    history: dict,
    test_acc: float,
    results_dir: str,
) -> str:
    """Genera y guarda graficas de perdida y accuracy en formato 2x2.

    Args:
        history: Diccionario con 'train_loss', 'dev_loss', 'train_acc', 'dev_acc'.
        test_acc: Accuracy final en test.
        results_dir: Directorio de resultados.

    Returns:
        Ruta a la imagen generada.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, ((ax_tl, ax_tr), (ax_bl, ax_br)) = plt.subplots(
        2, 2, sharex=True, figsize=(10, 6),
    )
    colors = iter(plt.rcParams["axes.prop_cycle"].by_key()["color"])

    # Titulo general con test accuracy
    fig.suptitle(
        f"DisCoCirc Training — Test Acc: {test_acc:.2%}",
        fontsize=13, fontweight="bold",
    )

    # (0,0) — Train Loss
    ax_tl.plot(epochs, history["train_loss"], color=next(colors))
    ax_tl.set_title("Training")
    ax_tl.set_ylabel("Loss")
    ax_tl.grid(alpha=0.3)

    # (0,1) — Validation Loss
    ax_tr.plot(epochs, history["dev_loss"], color=next(colors))
    ax_tr.set_title("Validation")
    ax_tr.grid(alpha=0.3)

    # (1,0) — Train Accuracy
    ax_bl.plot(epochs, history["train_acc"], color=next(colors))
    ax_bl.set_xlabel("Epoch")
    ax_bl.set_ylabel("Accuracy")
    ax_bl.grid(alpha=0.3)

    # (1,1) — Validation Accuracy + linea test
    c_val = next(colors)
    ax_br.plot(epochs, history["dev_acc"], color=c_val, label="Val Acc")
    ax_br.axhline(y=test_acc, color="g", linestyle="--",
                  label=f"Test Acc = {test_acc:.2%}", alpha=0.8)
    ax_br.set_xlabel("Epoch")
    ax_br.legend(fontsize="small")
    ax_br.grid(alpha=0.3)

    fig.tight_layout()
    path = os.path.join(results_dir, "curves.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Curves guardadas en: {path}")
    return path


def save_summary(
    history: dict,
    test_acc: float,
    test_loss: float,
    t_total: float,
    t_train: float,
    warmup_time: float,
    start_dt: str,
    config: dict,
    results_dir: str,
    w2v_mode: str = "none",
    symbol_stats: dict | None = None,
    time_w2v_seconds: float = 0.0,
    time_circuits_generation_seconds: float = 0.0,
    n_params: int = 0,
    n_trainable: int = 0,
) -> str:
    """Guarda un resumen de la ejecucion como JSON.

    Args:
        history: Historial de entrenamiento.
        test_acc: Accuracy en test.
        test_loss: Perdida en test.
        t_total: Tiempo total en segundos.
        t_train: Tiempo de entrenamiento en segundos.
        warmup_time: Tiempo de warmup en segundos.
        start_dt: Fecha/hora de inicio (ISO 8601).
        config: Configuracion usada (diccionario).
        results_dir: Directorio de resultados.
        w2v_mode: Modo Word2Vec usado (``'none'`` si no se uso).
        symbol_stats: Estadisticas de simbolos (de ``compute_symbol_stats``).
        time_w2v_seconds: Tiempo de entrenar/cargar Word2Vec en segundos.
        time_circuits_generation_seconds: Tiempo de generar circuitos en segundos.

    Returns:
        Ruta al archivo guardado.
    """
    summary = {
        "start_time": start_dt,
        "total_time_seconds": t_total,
        "training_time_seconds": t_train,
        "warmup_time_seconds": warmup_time,
        "time_w2v_seconds": time_w2v_seconds,
        "time_circuits_generation_seconds": time_circuits_generation_seconds,
        "test_accuracy": test_acc,
        "test_loss": test_loss,
        "best_dev_accuracy": max(history["dev_acc"]) if history["dev_acc"] else 0.0,
        "best_dev_loss": min(history["dev_loss"]) if history["dev_loss"] else 0.0,
        "epochs_completed": len(history["train_loss"]),
        "w2v_mode": w2v_mode,
        "n_params": n_params,
        "n_trainable": n_trainable,
        "config": config,
    }
    if symbol_stats:
        summary["symbol_stats"] = symbol_stats

    path = os.path.join(results_dir, "summary.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, ensure_ascii=False)
    print(f"Summary guardado en: {path}")
    return path


def save_raw_predictions(
    probs: torch.Tensor,
    labels,
    results_dir: str,
    filename: str = "raw_predictions.csv",
) -> str:
    """Guarda las predicciones crudas en un archivo CSV.

    Args:
        probs: Tensor de probabilidades, shape (N, 2).
        labels: Etiquetas one-hot (lista o tensor), shape (N, 2).
        results_dir: Directorio de resultados.
        filename: Nombre del archivo CSV.

    Returns:
        Ruta al archivo guardado.
    """
    if not isinstance(labels, np.ndarray):
        if isinstance(labels, torch.Tensor):
            labels = labels.cpu().numpy()
        else:
            labels = np.array(labels)

    if isinstance(probs, torch.Tensor):
        probs = probs.detach().cpu().numpy()

    true_label = np.argmax(labels, axis=1)
    pred_label = np.argmax(probs, axis=1)

    rows = np.column_stack([
        probs[:, 0],
        probs[:, 1],
        true_label,
        pred_label,
    ])

    header = "prob_class0,prob_class1,true_label,pred_label"
    path = os.path.join(results_dir, filename)
    np.savetxt(path, rows, delimiter=",", header=header, comments="",
               fmt="%.6f,%.6f,%d,%d")
    print(f"Raw predictions guardadas en: {path}")
    return path
