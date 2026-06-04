"""
Pipeline de entrenamiento para el modelo DisCoCirc.

Incluye:
  - Warmup (forward+backward con 1 circuito mediano para estimar tiempos)
  - Training loop con early stopping
  - Evaluacion en dev y test
  - Guardado de resultados (modelo, log, curvas, summary, predicciones)

DisCoCirc usa ``lambeq.PennyLaneModel.from_diagrams()`` que comparte
automaticamente parametros entre palabras iguales en distintos circuitos.
El modelo recibe una LISTA de circuitos (un circuito por review) y los
ejecuta secuencialmente.
"""

from __future__ import annotations

import gc
import os
import random
import time
from datetime import datetime
from typing import Any, Optional

import numpy as np
import torch

from config import DisCoCircConfig
from data_utils import filter_by_qubits, n_qubits
from utils import (
    accuracy,
    binary_cross_entropy,
    build_run_tag,
    circuit_metrics_stats,
    plot_curves,
    save_circuit_metrics,
    save_raw_predictions,
    save_summary,
    save_training_log,
)


# ──────────────────────────────────────────────
#  Warmup
# ──────────────────────────────────────────────


def warmup_estimate(
    model,
    train_circs: list,
    train_labels: list,
) -> float:
    """Realiza un forward+backward con 1 circuito (mediana de qubits) para
    estimar tiempos y verificar que los gradientes fluyen.

    Args:
        model: Modelo PennyLaneModel de lambeq.
        train_circs: Lista de circuitos de entrenamiento.
        train_labels: Lista de labels one-hot de entrenamiento.

    Returns:
        Tiempo de la iteracion en segundos.
    """
    # Encontrar circuito de tamano mediano
    sizes = [(n_qubits(c), i) for i, c in enumerate(train_circs)]
    sizes.sort()
    median_pos = len(sizes) // 2
    nq, idx = sizes[median_pos]
    print(f"  Warmup: 1 circuito de {nq} qubits (mediana)...")

    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    torch.manual_seed(42)
    t0 = time.perf_counter()

    y_hat = model([train_circs[idx]])
    label_tensor = torch.as_tensor([train_labels[idx]], dtype=torch.float)
    loss_val = binary_cross_entropy(y_hat, label_tensor)
    loss_val.backward()
    optimizer.step()

    torch_time = time.perf_counter() - t0

    # Verificar gradientes
    grad_norms = []
    for name, param in model.named_parameters():
        if param.grad is not None:
            gn = param.grad.norm().item()
            grad_norms.append((name, gn))
        else:
            grad_norms.append((name, None))

    has_grad = any(gn is not None and gn > 0 for _, gn in grad_norms)
    if not has_grad:
        print("    ATENCION! Ningun gradiente fluye a los parametros del circuito.")
        print("     Posibles causas:")
        print("       - diff_method inadecuado para la arquitectura")
        print("       - El backend no soporta el metodo de diferenciacion elegido")
    else:
        print("  Gradientes fluyendo correctamente:")
        for name, gn in grad_norms:
            if gn is not None:
                print(f"     {name}: grad_norm = {gn:.6f}")

    return torch_time


# ──────────────────────────────────────────────
#  Evaluacion
# ──────────────────────────────────────────────


@torch.no_grad()
def evaluate_epoch(
    model,
    circs: list,
    labels: list,
    batch_size: int,
) -> tuple[float, float]:
    """Evalua perdida y accuracy en un conjunto de circuitos sin gradiente.

    Los circuitos lambeq se pasan como lista (no como tensores).

    Args:
        model: Modelo PennyLaneModel.
        circs: Lista de circuitos lambeq.
        labels: Lista de labels one-hot.
        batch_size: Tamano de batch.

    Returns:
        ``(loss, accuracy)``.
    """
    if not circs:
        return 0.0, 0.0

    model.eval()
    total_loss = 0.0
    total_acc = 0.0
    total_n = 0

    for i in range(0, len(circs), batch_size):
        b_circs = circs[i:i + batch_size]
        b_labels = labels[i:i + batch_size]
        y_hat = model(b_circs)
        b_loss = binary_cross_entropy(y_hat, b_labels)
        b_acc = accuracy(y_hat, b_labels)
        n = len(b_circs)
        total_loss += b_loss.item() * n
        total_acc += b_acc * n
        total_n += n

    return total_loss / total_n, total_acc / total_n


# ──────────────────────────────────────────────
#  Entrenamiento con Early Stopping
# ──────────────────────────────────────────────


def train_with_early_stopping(
    model,
    train_circs: list,
    train_labels: list,
    dev_circs: list,
    dev_labels: list,
    config: DisCoCircConfig,
    results_dir: str,
) -> tuple[dict, float]:
    """Entrena el modelo con early stopping y scheduler configurable.

    Soporta dos tipos de scheduler:
      - ``'plateau'``: ReduceLROnPlateau (reduce LR cuando dev_loss se estanca).
      - ``'cosine'``: CosineAnnealingWarmRestarts (reinicia LR periodicamente
        para escapar de mesetas / barren plateaus). Recomendado para VQAs.

    Args:
        model: Modelo PennyLaneModel de lambeq.
        train_circs: Lista de circuitos de entrenamiento.
        train_labels: Lista de labels one-hot de entrenamiento.
        dev_circs: Lista de circuitos de validacion.
        dev_labels: Lista de labels one-hot de validacion.
        config: Configuracion del entrenamiento.
        results_dir: Directorio donde guardar resultados.

    Returns:
        ``(history, t_train)`` donde history es el diccionario de historial
        y t_train es el tiempo de entrenamiento en segundos.
    """
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )

    # ── Scheduler ──
    if config.scheduler_type == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.T_0,
            T_mult=config.T_mult,
            eta_min=config.lr * config.scheduler_factor,
        )
        print(f"  Scheduler: CosineAnnealingWarmRestarts "
              f"(T_0={config.T_0}, T_mult={config.T_mult}, "
              f"eta_min={config.lr * config.scheduler_factor:.2e})")
    else:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )
        print(f"  Scheduler: ReduceLROnPlateau "
              f"(factor={config.scheduler_factor}, patience={config.scheduler_patience})")

    history = {
        "train_loss": [],
        "train_acc": [],
        "dev_loss": [],
        "dev_acc": [],
        "lr": [],
    }

    best_dev_loss = float("inf")
    patience_counter = 0
    best_model_path = os.path.join(results_dir, "model.pth")

    t_start = time.perf_counter()

    def _fmt_eta(secs: float) -> str:
        """Formatea segundos a hh:mm:ss."""
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m:02d}m {s:02d}s"
        elif m > 0:
            return f"{m}m {s:02d}s"
        else:
            return f"{s}s"

    for epoch in range(1, config.epochs + 1):
        epoch_start = time.perf_counter()

        # ── Training ──
        model.train()
        idxs = list(range(len(train_circs)))
        random.shuffle(idxs)

        epoch_train_loss = 0.0
        epoch_train_acc = 0.0
        n_train_batches = 0

        for i in range(0, len(idxs), config.batch_size):
            b_idx = idxs[i:i + config.batch_size]
            b_circs = [train_circs[j] for j in b_idx]
            b_labels = [train_labels[j] for j in b_idx]

            optimizer.zero_grad()
            y_hat = model(b_circs)
            loss_val = binary_cross_entropy(y_hat, b_labels)
            acc_val = accuracy(y_hat, b_labels)

            loss_val.backward()
            optimizer.step()

            epoch_train_loss += loss_val.item()
            epoch_train_acc += acc_val
            n_train_batches += 1

        avg_train_loss = epoch_train_loss / n_train_batches
        avg_train_acc = epoch_train_acc / n_train_batches

        # ── Dev ──
        dev_loss, dev_acc = evaluate_epoch(
            model, dev_circs, dev_labels, config.batch_size
        )

        # ── Scheduler ──
        if config.scheduler_type == "cosine":
            scheduler.step()
        else:
            scheduler.step(dev_loss)
        current_lr = optimizer.param_groups[0]["lr"]

        # ── Tiempo de epoch ──
        epoch_time = time.perf_counter() - epoch_start
        total_elapsed = time.perf_counter() - t_start
        epochs_done = epoch
        epochs_left = config.epochs - epoch
        avg_epoch_time = total_elapsed / epochs_done
        eta = avg_epoch_time * epochs_left

        # ── Log ──
        history["train_loss"].append(avg_train_loss)
        history["train_acc"].append(avg_train_acc)
        history["dev_loss"].append(dev_loss)
        history["dev_acc"].append(dev_acc)
        history["lr"].append(current_lr)

        print(
            f"Epoch {epoch:3d}/{config.epochs} | "
            f"Train Loss: {avg_train_loss:.4f} Acc: {avg_train_acc:.4f} | "
            f"Dev Loss: {dev_loss:.4f} Acc: {dev_acc:.4f} | "
            f"LR: {current_lr:.2e} | "
            f"{_fmt_eta(epoch_time)} ETA: {_fmt_eta(eta)}"
        )

        # ── Early Stopping ──
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            patience_counter = 0
            torch.save(model.state_dict(), best_model_path)
            print(f"  -> Mejor modelo guardado (dev_loss={dev_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= config.patience:
                print(f"Early stopping en epoca {epoch}")
                break

        # ── Garbage collection ──
        if epoch % 10 == 0:
            gc.collect()

    t_train = time.perf_counter() - t_start

    # Cargar mejor modelo
    model.load_state_dict(torch.load(best_model_path))
    print(f"Mejor modelo cargado desde: {best_model_path}")

    return history, t_train


# ──────────────────────────────────────────────
#  Pipeline completo
# ──────────────────────────────────────────────


def _init_near_identity(model, init_scale: float = 0.01) -> None:
    """Inicializa los parametros del circuito cerca de la identidad.

    Asigna valores aleatorios pequenos (~Uniform(-scale, scale)) a los
    parametros del modelo. Esto mitiga el barren plateau porque el circuito
    empieza cerca de la identidad.

    Respeta los parametros congelados (requires_grad=False) que ya fueron
    fijados por Word2Vec encoding.

    Args:
        model: Modelo PennyLaneModel de lambeq.
        init_scale: Escala para inicializacion uniforme.
    """
    with torch.no_grad():
        for param in model.parameters():
            if param.requires_grad:  # No tocar parametros congelados
                param.uniform_(-init_scale, init_scale)
    frozen = sum(1 for p in model.parameters() if not p.requires_grad)
    if frozen > 0:
        print(f"  Near-identity init (escala={init_scale}), "
              f"{frozen} params congelados preservados")
    else:
        print(f"  Near-identity init (escala={init_scale})")


def _split_train_dev(
    data: list,
    dev_split: float,
    seed: int,
) -> tuple[list, list, list, list]:
    """Divide (circuit, label) en train y dev.

    Args:
        data: Lista de ``(circuito, label)``.
        dev_split: Fraccion para validacion.
        seed: Semilla para reproducibilidad.

    Returns:
        ``(train_circs, train_labels, dev_circs, dev_labels)``.
    """
    rng = random.Random(seed)
    rng.shuffle(data)
    n_dev = max(1, int(len(data) * dev_split))
    if n_dev >= len(data):
        n_dev = max(1, len(data) // 2)
        print(f"  Pocos circuitos ({len(data)}): dev={n_dev} "
              f"train={len(data) - n_dev}")
    dev = data[:n_dev]
    train = data[n_dev:]
    return (
        [c for c, _ in train], [l for _, l in train],
        [c for c, _ in dev],   [l for _, l in dev],
    )


def run_training(
    config: DisCoCircConfig,
    train_data: list,
    test_data: list,
    w2v_model=None,
    t_w2v: float = 0.0,
    t_circuits: float = 0.0,
) -> dict:
    """Ejecuta el pipeline completo de entrenamiento para DisCoCirc.

    Args:
        config: Configuracion DisCoCircConfig.
        train_data: Lista de ``(circuito, label)`` para entrenamiento.
        test_data: Lista de ``(circuito, label)`` para test.
        w2v_model: Modelo Word2Vec de gensim (opcional). Si es None y
            ``config.w2v_mode != 'none'``, se ignora el encoding.
        t_w2v: Tiempo de entrenar/cargar Word2Vec en segundos.
        t_circuits: Tiempo de generar circuitos en segundos.

    Returns:
        Diccionario con resultados del entrenamiento.
    """
    from lambeq import PennyLaneModel

    # ── Crear directorio de resultados ──
    tag = build_run_tag(config.dataset)
    results_dir = os.path.join(config.results_dir, tag)
    os.makedirs(results_dir, exist_ok=True)
    config.run_tag = tag
    config.results_path = results_dir

    # Guardar configuracion
    config.save(os.path.join(results_dir, "config.json"))

    start_dt = datetime.now().isoformat()
    t_total_start = time.perf_counter()

    # ── Fijar semillas ──
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)

    # ── Cabecera ──
    print("=" * 70)
    print("TRAIN_MODEL.PY — Entrenamiento DisCoCirc")
    print("=" * 70)
    print(f"  Inicio:          {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Dataset:         {config.dataset}")
    print(f"  Backend:         {config.backend}  (diff_method={config.diff_method})")
    print(f"  Max qubits:      {config.max_qubits or 'sin limite'}")
    print(f"  Epochs:          {config.epochs}  (batch={config.batch_size}, lr={config.lr})")
    print(f"  Weight decay:    {config.weight_decay}")
    print(f"  Dev split:       {config.dev_split}")
    print(f"  Patience:        {config.patience}")
    print(f"  Seed:            {config.seed}")
    print(f"  Scheduler:       {config.scheduler_type}")
    print("=" * 70)

    # ── Filtrar por max_qubits ──
    train_data = filter_by_qubits(train_data, config.max_qubits, "train")
    test_data = filter_by_qubits(test_data, config.max_qubits, "test")

    # ── Submuestreo ──
    if config.n_train is not None and len(train_data) > config.n_train:
        random.shuffle(train_data)
        train_data = train_data[:config.n_train]
        print(f"  Submuestreo train: {config.n_train} circuitos")
    if config.n_test is not None and len(test_data) > config.n_test:
        random.shuffle(test_data)
        test_data = test_data[:config.n_test]
        print(f"  Submuestreo test: {config.n_test} circuitos")

    print(f"  Tras filtro: train={len(train_data)} test={len(test_data)}")

    # ── Split train/dev ──
    train_circs, train_labels, dev_circs, dev_labels = _split_train_dev(
        train_data, config.dev_split, config.seed
    )
    test_circs = [c for c, _ in test_data]
    test_labels = [l for _, l in test_data]

    n_train = len(train_circs)
    n_dev = len(dev_circs)
    n_test = len(test_circs)

    print(f"  Split: train={n_train} dev={n_dev} test={n_test}")

    # ── Estadisticas de qubits ──
    all_q = [n_qubits(c) for c in train_circs + dev_circs + test_circs]
    if all_q:
        print(f"  Qubits globales: min={min(all_q)} max={max(all_q)} "
              f"media={sum(all_q)/len(all_q):.1f}")

    # ── Guardar metricas de circuitos ──
    q_stats = circuit_metrics_stats(train_circs, dev_circs, test_circs)
    save_circuit_metrics(
        q_stats,
        dataset=config.dataset,
        n_train=n_train,
        n_dev=n_dev,
        n_test=n_test,
        results_dir=results_dir,
    )

    # ── Crear modelo ──
    print("\nCreando modelo PennyLane...")
    all_circs = train_circs + dev_circs + test_circs
    model = PennyLaneModel.from_diagrams(
        all_circs,
        probabilities=True,
        normalize=True,
        backend_config={"backend": config.backend},
        diff_method=config.diff_method,
    )
    model.initialise_weights()
    print(f"  Simbolos (parametros compartidos): {len(model.symbols)}")
    n_params = sum(p.numel() for p in model.parameters())
    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Parametros totales: {n_params}")
    print(f"  Parametros entrenables: {n_trainable}")

    # ── Word2Vec encoding ──
    symbol_meta: dict = {}
    symbol_stats: dict = {}
    if config.w2v_mode != "none" and w2v_model is not None:
        from w2v_encoding import (
            identify_word_types,
            apply_w2v_init,
            get_symbol_metadata,
            compute_symbol_stats,
        )
        print(f"\nAplicando Word2Vec encoding: mode={config.w2v_mode}")
        symbol_types = identify_word_types(model.symbols)
        apply_w2v_init(
            model, w2v_model, symbol_types,
            config.w2v_mode, config.init_scale,
        )
        symbol_meta = get_symbol_metadata(model, symbol_types, w2v_model)
        symbol_stats = compute_symbol_stats(symbol_types, model)

        # Guardar metadatos de simbolos en archivo separado
        import json
        meta_path = os.path.join(results_dir, "symbol_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(symbol_meta, f, indent=2, ensure_ascii=False)
        print(f"  Metadatos de {len(symbol_meta)} simbolos guardados en: {meta_path}")
    elif config.w2v_mode != "none" and w2v_model is None:
        print(f"\nAVISO: w2v_mode={config.w2v_mode} pero no se proporciono "
              f"modelo Word2Vec. Usando inicializacion normal.")

    # ── Guardar metadatos basicos (parametros totales) para todos los modos ──
    if not symbol_meta:
        import json
        n_symbols = len(model.symbols)
        symbol_meta = {f"param_{i}": {"index": i} for i in range(n_symbols)}
        meta_path = os.path.join(results_dir, "symbol_metadata.json")
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(symbol_meta, f, indent=2, ensure_ascii=False)
        print(f"  Metadatos de {len(symbol_meta)} simbolos guardados en: {meta_path}")

    # ── Warmup ──
    print("\nWarmup (forward+backward con 1 circuito mediano)...")
    warmup_time = warmup_estimate(model, train_circs, train_labels)
    print(f"  Warmup time: {warmup_time:.4f}s")

    # ── Near-identity initialization ──
    _init_near_identity(model, init_scale=config.init_scale)

    # ── Entrenamiento ──
    print("\n" + "=" * 60)
    print("Iniciando entrenamiento...")
    print(f"  Train samples: {n_train}")
    print(f"  Dev samples:   {n_dev}")
    print(f"  Test samples:  {n_test}")
    print(f"  Batch size:    {config.batch_size}")
    print(f"  Max epochs:    {config.epochs}")
    print(f"  Patience:      {config.patience}")
    print("=" * 60)

    history, t_train = train_with_early_stopping(
        model,
        train_circs, train_labels,
        dev_circs, dev_labels,
        config,
        results_dir,
    )

    # ── Evaluacion en test ──
    print("\n" + "=" * 60)
    print("Evaluando en test...")
    test_loss, test_acc = evaluate_epoch(
        model, test_circs, test_labels, config.batch_size
    )
    print(f"  Test Loss: {test_loss:.4f}")
    print(f"  Test Acc:  {test_acc:.4f} ({test_acc:.2%})")

    t_total = time.perf_counter() - t_total_start

    # ── Guardar predicciones crudas ──
    model.eval()
    with torch.no_grad():
        test_probs = model(test_circs)
    save_raw_predictions(test_probs, test_labels, results_dir)

    # ── Guardar resultados ──
    save_training_log(history, results_dir)
    plot_curves(history, test_acc, results_dir)
    save_summary(
        history=history,
        test_acc=test_acc,
        test_loss=test_loss,
        t_total=t_total,
        t_train=t_train,
        warmup_time=warmup_time,
        start_dt=start_dt,
        config=config.to_dict(),
        results_dir=results_dir,
        w2v_mode=config.w2v_mode,
        symbol_stats=symbol_stats,
        time_w2v_seconds=t_w2v,
        time_circuits_generation_seconds=t_circuits,
        n_params=n_params,
        n_trainable=n_trainable,
    )

    # ── Mostrar tiempos ──
    def _fmt(secs: float) -> str:
        m, s = divmod(int(secs), 60)
        h, m = divmod(m, 60)
        if h > 0:
            return f"{h}h {m}m {s}s"
        elif m > 0:
            return f"{m}m {s}s"
        else:
            return f"{s}s"

    print(f"\n  Tiempo warmup:     {_fmt(warmup_time)}")
    print(f"  Tiempo entrenamiento: {_fmt(t_train)}")
    print(f"  Tiempo total:      {_fmt(t_total)}")

    print(f"\nResultados guardados en: {results_dir}")
    print("=" * 60)

    return {
        "history": history,
        "test_acc": test_acc,
        "test_loss": test_loss,
        "t_total": t_total,
        "t_train": t_train,
        "results_dir": results_dir,
    }
