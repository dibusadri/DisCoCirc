"""
Punto de entrada principal para DisCoCirc.

Soporta dos modos:
  - ``--generate``:  Genera circuitos DisCoCirc desde texto.
  - ``--train``:     Carga circuitos pre-generados y entrena el modelo.

Se pueden combinar ambos flags para generar y entrenar en secuencia.

Uso:
    python main.py --generate --dataset mc
    python main.py --train --dataset mc --circuits-dir circuits/run_tag
    python main.py --generate --train --dataset mc
"""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path


def _apply_maverick_patch() -> None:
    """Monkey-patch de torch.load para compatibilidad con checkpoint de Maverick.

    PyTorch >= 2.6 pone weights_only=True por defecto, pero el checkpoint
    de Maverick usa omegaconf.DictConfig. Fuente confiable (HuggingFace).
    """
    import torch as _torch
    _orig_torch_load = _torch.load

    def _patched_torch_load(*args, **kwargs):
        kwargs["weights_only"] = False
        return _orig_torch_load(*args, **kwargs)

    _torch.load = _patched_torch_load


def _load_circuits(circuits_dir: str) -> tuple[list, list]:
    """Carga circuitos pre-generados desde un directorio.

    Args:
        circuits_dir: Directorio que contiene train_circuits.pkl y
                      test_circuits.pkl.

    Returns:
        ``(train_data, test_data)``, cada uno como ``list[(circ, label)]``.
    """
    train_path = os.path.join(circuits_dir, "train_circuits.pkl")
    test_path = os.path.join(circuits_dir, "test_circuits.pkl")

    if not os.path.exists(train_path):
        raise FileNotFoundError(
            f"No se encontro train_circuits.pkl en {circuits_dir}. "
            f"Ejecuta primero con --generate."
        )
    if not os.path.exists(test_path):
        raise FileNotFoundError(
            f"No se encontro test_circuits.pkl en {circuits_dir}. "
            f"Ejecuta primero con --generate."
        )

    print(f"Cargando circuitos desde: {circuits_dir}")
    with open(train_path, "rb") as f:
        train_data = pickle.load(f)
    with open(test_path, "rb") as f:
        test_data = pickle.load(f)

    print(f"  Train: {len(train_data)} circuitos")
    print(f"  Test:  {len(test_data)} circuitos")

    return train_data, test_data


def _build_word_sets(config, tokenized_texts):
    """Construye conjuntos de palabras para marcado W2V en generacion.

    Usa POS tagging sobre los textos tokenizados para identificar
    sustantivos, y el vocabulario Word2Vec para palabras con embedding.

    Args:
        config: DisCoCircConfig.
        tokenized_texts: Lista de listas de tokens.

    Returns:
        (noun_set, word_set) donde noun_set son sustantivos y word_set
        son todas las palabras con embedding Word2Vec.
    """
    import nltk
    try:
        nltk.data.find('taggers/averaged_perceptron_tagger')
    except LookupError:
        nltk.download('averaged_perceptron_tagger', quiet=True)

    from data_utils import (
        train_word2vec, load_word2vec,
    )

    # Entrenar/cargar Word2Vec
    w2v_path = os.path.join(
        config.word2vec_dir,
        f"w2v_{config.dataset}_d{config.v_word2vec}.model",
    )
    if os.path.exists(w2v_path):
        w2v_model = load_word2vec(w2v_path)
    else:
        os.makedirs(config.word2vec_dir, exist_ok=True)
        w2v_model = train_word2vec(
            tokenized_texts, vector_size=config.v_word2vec, path=w2v_path
        )

    # Vocabulario Word2Vec
    word_set = {w for w in w2v_model.wv.key_to_index}

    # POS tagging para identificar sustantivos
    noun_set: set = set()
    for tokens in tokenized_texts:
        if not tokens:
            continue
        tagged = nltk.pos_tag(tokens)
        for word, pos in tagged:
            if pos.startswith('NN'):  # NN, NNS, NNP, NNPS
                noun_set.add(word.lower())

    print(f"  Word2Vec vocab: {len(word_set)} palabras")
    print(f"  Sustantivos detectados: {len(noun_set)}")
    print(f"  Interseccion: {len(noun_set & word_set)}")

    return noun_set, word_set


def _run_generate(config, resume: bool = False) -> None:
    """Ejecuta la generacion de circuitos DisCoCirc.

    Args:
        config: DisCoCircConfig con parametros de generacion.
        resume: Si es True, reanuda desde el ultimo checkpoint.
    """
    print("\n" + "=" * 70)
    print("MODO: GENERACION DE CIRCUITOS")
    print("=" * 70)

    # ── Preparar word sets si W2V activo ──
    noun_set: set = set()
    word_set: set = set()
    if config.w2v_mode != "none":
        from data_utils import load_mc, load_imdb, tokenize

        print("\nPreparando word sets para W2V...")
        if config.dataset == "mc":
            mc_dir = os.path.join(config.dataset_dir, "mc")
            train_items, dev_items, test_items = load_mc(mc_dir)
        elif config.dataset in ("imdb", "imdb_fixed"):
            train_items, dev_items, test_items = load_imdb(
                config.dataset_dir,
                subsample=config.n_train,
                dev_split=config.dev_split,
                seed=config.seed,
            )
        else:
            raise ValueError(f"Dataset desconocido: {config.dataset}")

        all_items = train_items + dev_items + test_items
        all_texts = [text for _, text in all_items]
        tokenized = [tokenize(t) for t in all_texts]
        noun_set, word_set = _build_word_sets(config, tokenized)

        # Pasar word sets a generate_circuits
        import generate_circuits as gencirc
        gencirc.W2V_MODE = config.w2v_mode
        gencirc.W2V_NOUN_SET = noun_set
        gencirc.W2V_WORD_SET = word_set
        gencirc.V_W2V = config.v_word2vec
    else:
        # Pasar v_word2vec aunque w2v_mode sea none (controla n_single_qubit_params)
        import generate_circuits as gencirc
        gencirc.V_W2V = config.v_word2vec

    # Aplicar monkey-patch antes de importar generate_circuits
    _apply_maverick_patch()

    from generate_circuits import generate_and_save
    generate_and_save(config, resume=resume)


def _run_train(config) -> dict:
    """Ejecuta el entrenamiento del modelo DisCoCirc.

    Args:
        config: DisCoCircConfig con parametros de entrenamiento.

    Returns:
        Diccionario con resultados del entrenamiento.
    """
    import time

    print("\n" + "=" * 70)
    print("MODO: ENTRENAMIENTO")
    print("=" * 70)

    # Cargar circuitos
    train_data, test_data = _load_circuits(config.circuits_dir)

    # ── Word2Vec (si w2v_mode != none) ──
    w2v_model = None
    t_w2v = 0.0
    if config.w2v_mode != "none":
        from data_utils import (
            load_mc,
            load_imdb,
            tokenize,
            train_word2vec,
            load_word2vec,
        )

        t_w2v_start = time.perf_counter()

        # Cargar textos de train+dev+test para entrenar Word2Vec
        if config.dataset == "mc":
            mc_dir = os.path.join(config.dataset_dir, "mc")
            train_items, dev_items, test_items = load_mc(mc_dir)
        elif config.dataset in ("imdb", "imdb_fixed"):
            train_items, dev_items, test_items = load_imdb(
                config.dataset_dir,
                subsample=config.n_train,
                dev_split=config.dev_split,
                seed=config.seed,
            )
        else:
            raise ValueError(f"Dataset desconocido: {config.dataset}")

        all_items = train_items + dev_items + test_items
        all_texts = [text for _, text in all_items]
        tokenized = [tokenize(t) for t in all_texts]

        # Intentar cargar Word2Vec guardado, si no existe entrenar
        w2v_path = os.path.join(
            config.word2vec_dir,
            f"w2v_{config.dataset}_d{config.v_word2vec}.model",
        )
        if os.path.exists(w2v_path):
            print(f"\nCargando Word2Vec desde: {w2v_path}")
            w2v_model = load_word2vec(w2v_path)
        else:
            print(f"\nEntrenando Word2Vec (dim={config.v_word2vec}) "
                  f"sobre {len(tokenized)} textos...")
            os.makedirs(config.word2vec_dir, exist_ok=True)
            w2v_model = train_word2vec(
                tokenized,
                vector_size=config.v_word2vec,
                path=w2v_path,
            )

        t_w2v = time.perf_counter() - t_w2v_start
        vocab_size = len(w2v_model.wv)
        print(f"  Vocabulario Word2Vec: {vocab_size} palabras")
        print(f"  Tiempo Word2Vec: {t_w2v:.1f}s")

    # Entrenar
    from train_model import run_training
    results = run_training(
        config, train_data, test_data,
        w2v_model=w2v_model,
        t_w2v=t_w2v,
    )

    return results


def main(argv: list[str] | None = None) -> None:
    """Punto de entrada principal.

    Args:
        argv: Argumentos de linea de comandos (None = usar sys.argv[1:]).
    """
    # Aplicar monkey-patch temprano (necesario para generate_circuits)
    _apply_maverick_patch()

    from config import DisCoCircConfig

    # ── Parsear argumentos ──
    if argv is None:
        argv = sys.argv[1:]

    # Detectar flags de accion antes del parseo normal
    do_generate = "--generate" in argv
    do_train = "--train" in argv
    do_resume = "--resume" in argv

    # Limpiar flags de accion para que argparse no falle
    argv_clean = [a for a in argv if a not in ("--generate", "--train", "--resume")]

    # Si no se especifica ninguna accion, mostrar ayuda
    if not do_generate and not do_train:
        print("DisCoCirc — Quantum Language Model Training")
        print("=" * 60)
        print("Especifica al menos una accion:")
        print("  --generate   Generar circuitos DisCoCirc")
        print("  --train      Entrenar modelo con circuitos pre-generados")
        print()
        print("Ejemplos:")
        print("  python main.py --generate --dataset mc")
        print("  python main.py --train --dataset mc "
              "--circuits-dir circuits/mc_run")
        print("  python main.py --generate --train --dataset mc")
        print()
        print("Para ver todas las opciones:")
        print("  python main.py --help")
        print("=" * 60)

        # Mostrar argparse help si no hay argumentos
        if not argv_clean:
            DisCoCircConfig.from_args(["--help"])
        return

    # Parsear configuracion
    config = DisCoCircConfig.from_args(argv_clean if argv_clean else None)

    print("=" * 70)
    print("DisCoCirc Pipeline")
    print("=" * 70)
    print(f"  Dataset:       {config.dataset}")
    print(f"  Seed:          {config.seed}")
    if do_generate:
        print(f"  Accion:        generate + train" if do_train else "  Accion:        generate")
    else:
        print(f"  Accion:        train")
    if do_train:
        print(f"  Circuits dir:  {config.circuits_dir}")
        print(f"  Batch size:    {config.batch_size}")
        print(f"  Epochs:        {config.epochs}")
        print(f"  LR:            {config.lr}")
        print(f"  Backend:       {config.backend}")
        print(f"  Diff method:   {config.diff_method}")
    print("=" * 70)

    try:
        # ── Generar circuitos ──
        if do_generate:
            _run_generate(config, resume=do_resume)

        # ── Entrenar ──
        if do_train:
            results = _run_train(config)

            print(f"\n" + "=" * 70)
            print("RESUMEN FINAL")
            print("=" * 70)
            print(f"  Test accuracy:   {results['test_acc']:.4f} "
                  f"({results['test_acc']:.2%})")
            print(f"  Test loss:       {results['test_loss']:.4f}")
            print(f"  Tiempo total:    {results['t_total']:.1f}s")
            print(f"  Resultados en:   {results['results_dir']}")
            print("=" * 70)

    except Exception as e:
        print(f"\nError: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
