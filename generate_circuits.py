"""
generate_circuits.py
====================
Genera circuitos DisCoCirc a partir de un dataset de texto (IMDb o MC) y
los guarda a disco con metricas (profundidad, no qubits, puertas, etc.).

Datasets soportados:
  - imdb         : reviews de peliculas (sentimiento, HuggingFace)
  - mc           : frases cortas comida/software (clasificacion, lambeq)
  - mc_discocirc : multi-frase con correferencia (clasificacion, lambeq)

Uso:
    python generate_circuits.py

Los circuitos se guardan en OUTPUT_DIR, en subcarpeta por ejecucion
(e.g. 'circuits/290326_r5_f2_mnf2/').
"""

import json
import logging
import multiprocessing as mp
import os
import pickle
import random
import re
import sys
import time
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path

from data_utils import load_mc as _data_load_mc, load_imdb as _data_load_imdb, tokenize as _data_tokenize

import matplotlib
matplotlib.use("Agg")  # backend sin GUI (funciona en workers/WSL)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from tqdm import tqdm

# ───────────────────────── Configuracion (valores por defecto) ─────────────────

SEED = 69
DATASET = "imdb"       # "imdb" | "mc" | "mc_discocirc"
N_TRAIN = 2000
N_TEST = 500
MAX_SENTENCES = 5
MIN_NOUN_FREQ = 1
N_LAYERS = 1
OB_MAP_N = 1          # qubits por tipo noun
OB_MAP_T = 1          # qubits por tipo text
MAX_QUBITS = None      # None = sin limite; si se fija, reintenta con menos frases
ETA_WARNING_HOURS = 8  # avisar si el ETA supera este umbral
USE_LOCAL = False                           # True → almacenamiento local (evita OneDrive)
LOCAL_CIRCUITS = Path(r"C:\TFM\circuits_discocirc")   # ruta local para circuitos

# Workers: cada uno carga Maverick+DepCCG (~3.5 GB RAM + ~1.8 GB VRAM).
# Con 32 GB RAM / 8 GB VRAM, 2 workers van sobrados.
# Pon 1 para modo secuencial (sin multiprocessing).
N_WORKERS = 3


def _prompt_int(name, default):
    """Pide un entero por teclado; Enter acepta el valor por defecto."""
    raw = input(f"  {name} [{default}]: ").strip()
    if not raw:
        return default
    return int(raw)


def _ask_config():
    """Pregunta interactivamente si se quieren modificar los parametros."""
    global SEED, N_TRAIN, N_TEST, MAX_SENTENCES, MIN_NOUN_FREQ
    global N_LAYERS, OB_MAP_N, OB_MAP_T, N_WORKERS, MAX_QUBITS
    global DATASET, USE_LOCAL

    # Dataset
    print("\nDatasets: imdb | mc | mc_discocirc")
    raw_ds = input(f"  DATASET [{DATASET}]: ").strip().lower()
    if raw_ds in ("imdb", "mc", "mc_discocirc"):
        DATASET = raw_ds

    # Almacenamiento local
    raw_loc = input(f"Guardar en ruta local ({LOCAL_CIRCUITS})? (s/N): ").strip().lower()
    if raw_loc == "s":
        USE_LOCAL = True

    resp = input("\nIntroducir parametros por teclado? (s/N): ").strip().lower()
    if resp == "s":
        print("  (pulsa Enter para mantener el valor por defecto)")
        N_TRAIN = _prompt_int("N_TRAIN", N_TRAIN)
        N_TEST = _prompt_int("N_TEST", N_TEST)
        MAX_SENTENCES = _prompt_int("MAX_SENTENCES", MAX_SENTENCES)
        MIN_NOUN_FREQ = _prompt_int("MIN_NOUN_FREQ", MIN_NOUN_FREQ)

        raw_mq = input(f"  MAX_QUBITS [{MAX_QUBITS or 'None (sin limite)'}]: ").strip()
        if raw_mq and raw_mq.lower() != "none":
            MAX_QUBITS = int(raw_mq)

        resp_adv = input("\n  Parametros avanzados? (s/N): ").strip().lower()
        if resp_adv == "s":
            SEED = _prompt_int("SEED", SEED)
            N_LAYERS = _prompt_int("N_LAYERS", N_LAYERS)
            OB_MAP_N = _prompt_int("OB_MAP_N", OB_MAP_N)
            OB_MAP_T = _prompt_int("OB_MAP_T", OB_MAP_T)
            N_WORKERS = _prompt_int("N_WORKERS", N_WORKERS)


def _build_run_tag():
    """Genera el tag de ejecucion y OUTPUT_DIR tras fijar la config."""
    ds_prefix = {"imdb": "", "mc": "mc_", "mc_discocirc": "mcd_", "imdb_fixed": "imdbf_"}[DATASET]
    nmax = f"_nmax{MAX_QUBITS}" if MAX_QUBITS else ""
    tag = (
        f"{ds_prefix}{datetime.now().strftime('%H%M_%d%m%y')}"
        f"_r{N_TRAIN}_f{MAX_SENTENCES}_mnf{MIN_NOUN_FREQ}{nmax}"
    )
    base = LOCAL_CIRCUITS  # siempre usar ruta local (C:\TFM\circuits_discocirc\)
    return tag, base / tag


def _find_resume_dir(base_dir, ds_prefix):
    """Busca el directorio mas reciente en base_dir que contenga checkpoints
    y coincida con el prefijo de dataset.

    Args:
        base_dir: Path al directorio base donde buscar.
        ds_prefix: Prefijo del dataset ('' para imdb, 'mc_' para mc, etc.).

    Returns:
        Path al directorio mas reciente con checkpoints, o None si no hay.
    """
    if not base_dir.exists():
        return None

    matching = []
    for d in base_dir.iterdir():
        if not d.is_dir():
            continue
        if ds_prefix and not d.name.startswith(ds_prefix):
            continue
        if any(d.glob("*_checkpoint.pkl")):
            matching.append(d)

    if not matching:
        return None

    matching.sort(key=lambda p: p.stat().st_mtime, reverse=True)
    return matching[0]

# ───────────────────────── Logging ─────────────────────────

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ───────────────────────── Preprocesamiento ─────────────────────────


def map_label(label_id: int) -> list[int]:
    return [1, 0] if int(label_id) == 0 else [0, 1]


def clean_text(text: str) -> str:
    return (
        text.replace("<br /><br />", " ")
        .replace("<br />", " ")
        .replace("<br/>", " ")
        .lower()
    )


def truncate_to_n_sentences(text: str, n: int) -> str:
    """Devuelve las primeras `n` frases del texto."""
    chunks = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    if len(chunks) <= n:
        return text.strip()
    return ". ".join(chunks[:n]) + "."


# ── MC dataset ───────────────────────────────────────────────────────────────

_MC_BASE_URL = (
    "https://raw.githubusercontent.com/Quantinuum/lambeq-docs/"
    "main/docs/examples/datasets"
)
_MC_CACHE_DIR = Path("datasets") / "mc"

# NOTA: mc usa el dataset base de una sola frase desde GitHub.
# mc_discocirc usa el de varias frases con correferencia.
# Ambos se descargan automaticamente la primera vez.
_MC_FILES = {
    "mc": ("mc_train_data.txt", "mc_test_data.txt", "mc_dev_data.txt"),
    "mc_discocirc": (
        "discocirc_mc_train_data.txt",
        "discocirc_mc_test_data.txt",
        "discocirc_mc_dev_data.txt",
    ),
}


def _ensure_mc_files(variant):
    """Descarga ficheros MC desde GitHub si no estan en cache."""
    import urllib.request
    _MC_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for fname in _MC_FILES[variant]:
        local = _MC_CACHE_DIR / fname
        if local.exists():
            continue
        url = f"{_MC_BASE_URL}/{fname}"
        log.info(f"Descargando {fname}...")
        urllib.request.urlretrieve(url, local)
    log.info(f"Ficheros MC en: {_MC_CACHE_DIR.resolve()}")


def _parse_mc_file(path):
    """Lee fichero MC ('0  texto .' por linea) → [(label_onehot, text)]."""
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            label_id = int(line[0])
            text = line[1:].strip()
            items.append((map_label(label_id), text))
    return items


# ───────────────────── Funciones de circuito ─────────────────────

def _gpu_info():
    """Devuelve (gpu_name, vram_gb) o (None, 0) si no hay GPU."""
    try:
        import torch
        if torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            return props.name, props.total_memory / (1024**3)
        # Build con CUDA pero device no visible en proceso principal
        # (los workers pueden detectarlo igualmente via pytorch-lightning)
        cuda_ver = getattr(torch.version, "cuda", None)
        if cuda_ver:
            log.info(
                f"torch build CUDA {cuda_ver} detectado, pero "
                f"torch.cuda.is_available()=False en proceso principal. "
                f"Los workers usaran GPU si esta disponible."
            )
            return f"CUDA {cuda_ver} (verificar en workers)", 0
    except Exception as e:
        log.debug(f"GPU detection: {e}")
    return None, 0


W2V_MODE = "none"
"""Modo Word2Vec: 'none', 'nouns_fixed', 'all_init', 'fanin_only'."""
W2V_NOUN_SET: set = set()
"""Conjunto de palabras clasificadas como sustantivos."""
W2V_WORD_SET: set = set()
"""Conjunto de palabras con embedding Word2Vec (todas las palabras)."""
V_W2V = 8
"""Dimension de Word2Vec (controla n_single_qubit_params del ansatz)."""

N_VERB_PARAMS = 0
"""Numero de parametros para cajas multi-qubit (0 = default Sim4Ansatz)."""


def _worker_config():
    """Empaqueta las variables de config que los workers necesitan."""
    return {
        "MIN_NOUN_FREQ": MIN_NOUN_FREQ,
        "OB_MAP_N": OB_MAP_N,
        "OB_MAP_T": OB_MAP_T,
        "N_LAYERS": N_LAYERS,
        "MAX_QUBITS": MAX_QUBITS,
        "MAX_SENTENCES": MAX_SENTENCES,
        "W2V_MODE": W2V_MODE,
        "W2V_NOUN_SET": W2V_NOUN_SET,
        "W2V_WORD_SET": W2V_WORD_SET,
        "V_W2V": V_W2V,
        "N_VERB_PARAMS": N_VERB_PARAMS,
    }

def _init_worker(config=None):
    """Inicializa parser y reader dentro de cada worker (no son pickleables)."""
    global MIN_NOUN_FREQ, OB_MAP_N, OB_MAP_T, N_LAYERS, MAX_QUBITS, MAX_SENTENCES
    global W2V_MODE, W2V_NOUN_SET, W2V_WORD_SET, V_W2V, N_VERB_PARAMS
    if config is not None:
        MIN_NOUN_FREQ = config["MIN_NOUN_FREQ"]
        OB_MAP_N = config["OB_MAP_N"]
        OB_MAP_T = config["OB_MAP_T"]
        N_LAYERS = config["N_LAYERS"]
        MAX_QUBITS = config["MAX_QUBITS"]
        MAX_SENTENCES = config["MAX_SENTENCES"]
        W2V_MODE = config.get("W2V_MODE", "none")
        W2V_NOUN_SET = config.get("W2V_NOUN_SET", set())
        W2V_WORD_SET = config.get("W2V_WORD_SET", set())
        V_W2V = config.get("V_W2V", 8)
        N_VERB_PARAMS = config.get("N_VERB_PARAMS", 0)
    # ── Suprimir warnings, barras internas y mensajes stderr ──
    import warnings
    warnings.filterwarnings("ignore")  # silenciar TODOS los warnings de Python
    os.environ["TQDM_DISABLE"] = "1"                # suprime tqdm interno de depccg
    os.environ["TOKENIZERS_PARALLELISM"] = "false"  # warning HF tokenizers
    os.environ["TRANSFORMERS_NO_ADVISORY_WARNINGS"] = "1"

    # Suprimir torch C++ warnings (triton, etc.) y logging verboso
    import torch
    for _name in (
        "pytorch_lightning", "lightning", "lightning.pytorch",
        "transformers", "torch", "torch.utils",
        "maverick", "depccg",
    ):
        logging.getLogger(_name).setLevel(logging.ERROR)

    import transformers
    transformers.logging.set_verbosity_error()

    # Monkey-patch tqdm para que las barras internas de depccg sean silenciosas
    import tqdm as _tqdm_mod
    _OrigTqdm = _tqdm_mod.tqdm
    class _SilentTqdm(_OrigTqdm):
        def __init__(self, *args, **kwargs):
            kwargs["disable"] = True
            super().__init__(*args, **kwargs)
    _tqdm_mod.tqdm = _SilentTqdm

    from lambeq import AtomicType, BobcatParser, DepCCGParser, Sim4Ansatz
    from lambeq.backend.grammar import Box, Ty
    from lambeq.backend.quantum import Id, qubit
    from lambeq.experimental.discocirc import (
        DisCoCircReader,
        MaverickCoreferenceResolver,
    )

    np.bool = bool  # compat shim (depccg/chainer usan np.bool)

    class _DepCCGAsBobcat(BobcatParser):
        def __init__(self):
            self._dep_parser = DepCCGParser(lang="en")

        def sentence2diagram(self, sentence, tokenised=False):
            return self._dep_parser.sentence2diagram(sentence, tokenised=tokenised)

    class _SimpleAnsatz(Sim4Ansatz):
        """Sim4Ansatz con numero configurable de parametros multi-qubit."""

        def __init__(self, ob_map, n_layers, n_single_qubit_params, n_verb_params=1):
            super().__init__(ob_map, n_layers, n_single_qubit_params)
            self.n_verb_params = n_verb_params

        def params_shape(self, n_qubits):
            if n_qubits == 1:
                return super().params_shape(n_qubits)
            return (self.n_verb_params,)

        def circuit(self, n_qubits, params):
            if n_qubits == 1:
                return super().circuit(n_qubits, params)
            circuit = Id(qubit ** n_qubits)
            for i in range(self.n_verb_params):
                ctrl = i % (n_qubits - 1)
                tgt = ctrl + 1
                circuit = circuit.CRx(params[i], ctrl, tgt)
            return circuit

    global _reader, _ansatz, _T, _N, _Box, _Ty

    _N = AtomicType.NOUN
    _T = Ty("t")
    _Box = Box
    _Ty = Ty

    # parche: PyTorch >=2.6 pone weights_only=True por defecto, pero el checkpoint
    # de Maverick usa omegaconf.DictConfig. Fuente confiable (HuggingFace).
    _orig_torch_load = torch.load
    def _patched_torch_load(*args, **kwargs):
        kwargs['weights_only'] = False
        return _orig_torch_load(*args, **kwargs)
    torch.load = _patched_torch_load

    import contextlib, io
    # Redirigir stdout Y stderr para capturar mensajes de carga internos
    with contextlib.redirect_stdout(io.StringIO()), \
         contextlib.redirect_stderr(io.StringIO()):
        parser = _DepCCGAsBobcat()
        coref = MaverickCoreferenceResolver()
    _reader = DisCoCircReader(parser=parser, coref_resolver=coref)

    # restauro torch.load original
    torch.load = _orig_torch_load

    n_spq = V_W2V
    if N_VERB_PARAMS > 0:
        _ansatz = _SimpleAnsatz({_N: OB_MAP_N, _T: OB_MAP_T}, n_layers=N_LAYERS,
                                n_single_qubit_params=n_spq,
                                n_verb_params=N_VERB_PARAMS)
    else:
        _ansatz = Sim4Ansatz({_N: OB_MAP_N, _T: OB_MAP_T}, n_layers=N_LAYERS,
                             n_single_qubit_params=n_spq)


def _circuit_depth_parallel(circ):
    """Profundidad real del circuito contando capas paralelizables."""
    n_qubits = max(len(circ.dom), len(circ.cod))
    if n_qubits == 0:
        return 0
    qubit_depth = [0] * n_qubits
    for layer in circ.layers:
        offset = len(layer.left)
        n = len(layer.box.dom)
        if n == 0:
            continue
        affected = range(offset, min(offset + n, n_qubits))
        if not affected:
            continue
        gate_layer = max(qubit_depth[q] for q in affected) + 1
        for q in affected:
            qubit_depth[q] = gate_layer
    return max(qubit_depth) if any(d > 0 for d in qubit_depth) else 0


def _circuit_metrics(circ):
    gate_names = []
    n_2q = 0
    for box in circ.boxes:
        name = type(box).__name__
        gate_names.append(name)
        if len(box.dom) >= 2:
            n_2q += 1

    widths = [
        max(len(layer.dom), len(layer.cod))
        for layer in circ.layers
        if hasattr(layer, "dom") and hasattr(layer, "cod")
    ]
    n_qubits = max(widths) if widths else max(len(circ.dom), len(circ.cod))

    return {
        "depth_sequential": len(circ.layers),
        "depth_parallel": _circuit_depth_parallel(circ),
        "n_qubits": n_qubits,
        "n_gates_total": len(circ.boxes),
        "n_2qubit_gates": n_2q,
        "gate_breakdown": dict(Counter(gate_names)),
    }


def _warmup_noop(_x):
    """Tarea trivial para forzar init de workers. Tambien reporta GPU."""
    import torch
    cuda_build = torch.version.cuda  # no inicializa CUDA runtime, solo lee la version de build
    return f"GPU: CUDA {cuda_build} build" if cuda_build else "GPU: build CPU-only"


def _mark_boxes_for_w2v(diag, w2v_mode, noun_set, word_set):
    """Renombra cajas del diagrama con prefijos segun modo W2V.

    Los prefijos son detectados posteriormente por ``w2v_encoding.py``
    para aplicar el tratamiento Word2Vec correspondiente:

    - ``NF_``: sustantivo fijo (nouns_fixed / fanin_only)
    - ``W2V_``: palabra con Word2Vec (all_init)
    - ``FZ_``: congelado (fanin_only, todo menos fan-in)
    """
    import re

    for bx in diag.boxes:
        name = bx.name.strip()
        # No renombrar cajas estructurales ni fan-in
        if "fan" in name.lower():
            continue
        if re.match(r'^(CAP|CUP|SWAP|Spider|Ket|Bra|[RH]|Rx|Ry|Rz|CR[xyz]|CX|Discard|Id|__)', name):
            continue

        # Extraer palabra base (sin anotaciones LaTeX)
        base = name.split("$")[0].strip().lower()

        if w2v_mode == "fanin_only":
            # Congelar todo excepto fan-in
            bx.name = f"FZ_{bx.name}"
        elif w2v_mode == "nouns_fixed":
            if base in noun_set:
                bx.name = f"NF_{bx.name}"
        elif w2v_mode == "all_init":
            if base in word_set:
                bx.name = f"W2V_{bx.name}"


def _generate_one(args):
    """Worker: genera un circuito a partir de (idx, full_text, label).

    Si MAX_QUBITS esta fijado y el circuito lo excede, reintenta
    con menos frases hasta llegar a 1.  Si aun asi excede, falla.
    """
    idx, full_text, label = args
    t0 = time.time()
    try:
        from lambeq.backend.grammar import Box, Ty

        max_s = MAX_SENTENCES
        # Solo reintentar con menos frases si hay limite de qubits
        min_s = 1 if MAX_QUBITS is not None else max_s

        for n_sents in range(max_s, min_s - 1, -1):
            text = truncate_to_n_sentences(full_text, n_sents)
            try:
                raw_diag = _reader.text2circuit(
                    text,
                    sandwich=True,
                    min_noun_freq=MIN_NOUN_FREQ,
                    rewrite_rules=("determiner", "auxiliary"),
                )

                if raw_diag is None or len(raw_diag.cod) == 0:
                    raise ValueError(
                        f"Diagrama vacio. Texto: '{text[:80]}'"
                    )

                fan_in = Box(name="fan in", dom=raw_diag.cod, cod=_T)
                diag = raw_diag >> fan_in

                # ── Word2Vec box marking (antes del ansatz) ──
                if W2V_MODE != "none":
                    _mark_boxes_for_w2v(diag, W2V_MODE, W2V_NOUN_SET, W2V_WORD_SET)

                circ = _ansatz(diag)
                metrics = _circuit_metrics(circ)

                # Comprobar limite de qubits
                if MAX_QUBITS is not None and metrics["n_qubits"] > MAX_QUBITS:
                    raise ValueError(
                        f"Circuito con {metrics['n_qubits']} qubits > "
                        f"MAX_QUBITS={MAX_QUBITS}"
                    )

                # Exito
                metrics["n_sentences_used"] = n_sents
                circ_bytes = pickle.dumps(circ)
                elapsed = time.time() - t0
                return {
                    "idx": idx,
                    "circ_bytes": circ_bytes,
                    "label": label,
                    "metrics": metrics,
                    "error": None,
                    "time": elapsed,
                }

            except Exception:
                if n_sents > min_s:
                    continue  # reintentar con menos frases
                raise  # sin mas reintentos, propagar error

    except Exception:
        import traceback
        elapsed = time.time() - t0
        return {
            "idx": idx,
            "circ_bytes": None,
            "label": label,
            "metrics": None,
            "error": traceback.format_exc(),
            "time": elapsed,
        }


# ───────────────────── Pipeline principal ─────────────────────


def _load_imdb():
    """Carga dataset IMDb (HuggingFace)."""
    from datasets import load_dataset
    log.info("Cargando dataset IMDb...")
    imdb = load_dataset("imdb")
    train_raw = [
        (map_label(x["label"]), clean_text(x["text"])) for x in imdb["train"]
    ]
    test_raw = [
        (map_label(x["label"]), clean_text(x["text"])) for x in imdb["test"]
    ]
    return train_raw, test_raw


def _load_imdb_fixed():
    """Carga dataset IMDb pre-procesado (mismo subset para ambos modelos).

    Los ficheros son generados por ``scripts/preprocess_imdb.py``.
    Ejecuta ese script UNA VEZ antes de usar --dataset imdb_fixed.

    Busca primero en C:\\TFM\\datasets\\imdb_fixed\\, luego junto al repo.

    Returns:
        ``(train_raw, test_raw)`` donde cada uno es ``list[(label_onehot, text)]``.
    """
    from data_utils import _parse_mc_file

    # Posibles ubicaciones del dataset pre-procesado
    candidates = [
        Path(r"C:\TFM\datasets\imdb_fixed"),
        Path(__file__).resolve().parent / "datasets" / "imdb_fixed",
    ]

    fixed_dir = None
    for p in candidates:
        if p.is_dir():
            fixed_dir = p
            break

    if fixed_dir is None:
        print("\n" + "=" * 60)
        print("  Dataset imdb_fixed no encontrado.")
        print("=" * 60)
        print(f"  Buscado en:")
        for p in candidates:
            print(f"    - {p}")
        print(f"\n  Para generarlo, ejecuta:")
        print(f"    python scripts/preprocess_imdb.py")
        print("=" * 60 + "\n")
        raise FileNotFoundError(
            f"Dataset imdb_fixed no encontrado. "
            f"Ejecuta 'python scripts/preprocess_imdb.py' primero."
        )

    train_items = _parse_mc_file(os.path.join(fixed_dir, "train.txt"))
    dev_items = _parse_mc_file(os.path.join(fixed_dir, "dev.txt"))
    test_items = _parse_mc_file(os.path.join(fixed_dir, "test.txt"))

    # train+dev combinados como train (train_model.py hara su propio split)
    train_raw = [(map_label(lbl), txt) for lbl, txt in train_items + dev_items]
    test_raw = [(map_label(lbl), txt) for lbl, txt in test_items]

    log.info(f"Dataset imdb_fixed ({fixed_dir}): "
             f"{len(train_raw)} train+dev, {len(test_raw)} test")
    return train_raw, test_raw


def _load_mc():
    """Carga dataset MC desde GitHub (Quantinuum/lambeq-docs).

    Dos variantes:
      - 'mc' (base): una sola frase por texto, dataset clasico de la literatura.
      - 'mc_discocirc': varias frases con correferencia para DisCoCirc.

    Ambos se descargan automaticamente desde GitHub la primera vez.
    train+dev se combinan en train (train_model.py hace su propio split).
    """
    _ensure_mc_files(DATASET)

    if DATASET == "mc_discocirc":
        prefix = "discocirc_mc"
    else:
        prefix = "mc"

    train_raw = _parse_mc_file(_MC_CACHE_DIR / f"{prefix}_train_data.txt")
    dev_raw = _parse_mc_file(_MC_CACHE_DIR / f"{prefix}_dev_data.txt")
    test_raw = _parse_mc_file(_MC_CACHE_DIR / f"{prefix}_test_data.txt")
    train_raw.extend(dev_raw)  # dev → train (train_model.py hace su propio split)

    log.info(f"Dataset {DATASET}: {len(train_raw)} train (inc. dev), {len(test_raw)} test")
    return train_raw, test_raw


def load_and_prepare_data():
    global N_TRAIN, N_TEST

    if DATASET == "imdb":
        train_raw, test_raw = _load_imdb()
    elif DATASET in ("mc", "mc_discocirc"):
        train_raw, test_raw = _load_mc()
    elif DATASET == "imdb_fixed":
        train_raw, test_raw = _load_imdb_fixed()
    else:
        raise ValueError(f"Dataset desconocido: {DATASET}")

    # Ajustar si se piden mas textos de los disponibles
    if N_TRAIN > len(train_raw):
        log.warning(f"N_TRAIN={N_TRAIN} > disponibles ({len(train_raw)}). Ajustado.")
        N_TRAIN = len(train_raw)
    if N_TEST > len(test_raw):
        log.warning(f"N_TEST={N_TEST} > disponibles ({len(test_raw)}). Ajustado.")
        N_TEST = len(test_raw)

    random.Random(SEED).shuffle(train_raw)
    random.Random(SEED).shuffle(test_raw)

    train_items = [
        (i, text, label)
        for i, (label, text) in enumerate(train_raw[:N_TRAIN])
    ]
    test_items = [
        (i, text, label)
        for i, (label, text) in enumerate(test_raw[:N_TEST])
    ]
    return train_items, test_items


def generate_batch(items, desc, split_name, pool=None, previous_results=None):
    """Genera circuitos. Usa pool si se proporciona, si no secuencial.

    Incluye resiliencia frente a crashes de workers: si el pipe IPC
    del pool se corrompe, captura la excepcion y procesa los items
    restantes secuencialmente. Ademas guarda checkpoints incrementales
    cada 10% para no perder todo el trabajo si el proceso principal
    crashea.

    Args:
        items: Lista de (idx, text, label) a procesar.
        desc: Descripcion para la barra de progreso.
        split_name: Nombre del split (train/test).
        pool: Pool de multiprocessing o None para secuencial.
        previous_results: Resultados previos cargados desde checkpoint.
                          Si se proporciona, se filtran los items ya procesados.
    """
    original_total = len(items)

    if previous_results:
        results = list(previous_results)
        completed_indices = {r["idx"] for r in previous_results}
        # Filtrar items ya procesados
        items = [item for item in items if item[0] not in completed_indices]
        if not items:
            log.info(
                f"[{split_name}] Ya completado: {len(results)} circuitos. "
                f"Nada que procesar."
            )
            return results
        log.info(
            f"[{split_name}] Reanudando: {len(results)} procesados, "
            f"{len(items)} pendientes."
        )
        success = sum(1 for r in previous_results if r["error"] is None)
        fail = sum(1 for r in previous_results if r["error"] is not None)
        times = [r["time"] for r in previous_results]
        total = original_total
    else:
        results = []
        completed_indices = set()
        success = 0
        fail = 0
        times = []
        total = original_total

    milestone = max(1, total // 10)  # cada 10%
    eff_workers = N_WORKERS if pool is not None else 1

    pending = len(items)
    if pool is not None:
        log.info(f"Generando {pending} circuitos ({split_name}) con {N_WORKERS} workers...")
    else:
        log.info(f"Generando {pending} circuitos ({split_name}) secuencialmente...")
    t_start = time.time()

    # Generador que abstrae pool vs secuencial, con fallback ante crash de worker
    def _iter_results():
        nonlocal pool
        if pool is not None:
            try:
                for result in pool.imap_unordered(_generate_one, items):
                    completed_indices.add(result['idx'])
                    yield result
            except (OSError, AssertionError, EOFError, pickle.PickleError) as e:
                log.error(
                    f"[{split_name}] Error de comunicacion con pool: {e}. "
                    f"Procesando {total - len(completed_indices)} items "
                    f"restantes secuencialmente..."
                )
                if pool is not None:
                    pool.terminate()
                    pool = None
                # Fallback secuencial para items no completados
                for item in items:
                    if item[0] not in completed_indices:
                        yield _generate_one(item)
        else:
            for item in items:
                yield _generate_one(item)

    pbar = tqdm(total=total, desc=desc, unit="circ", dynamic_ncols=True, disable=False,
                initial=len(results))
    for result in _iter_results():
        results.append(result)
        times.append(result["time"])
        if result["error"] is None:
            success += 1
        else:
            fail += 1
            err_short = result["error"].strip().split("\n")[-1]
            log.warning(
                f"[{split_name}] idx={result['idx']} FALLO: {err_short}"
            )

        done = success + fail
        pbar.update(1)
        avg_t = sum(times) / len(times)

        # actualizar barra
        elapsed = time.time() - t_start
        remaining = avg_t * (total - done) / eff_workers
        pbar.set_postfix_str(
            f"ok={success} fail={fail} "
            f"avg={avg_t:.1f}s/circ "
            f"ETA={timedelta(seconds=int(remaining))}"
        )

        # hito cada 10%
        if done % milestone == 0 or done == total:
            eta_total = avg_t * total / eff_workers
            log.info(
                f"[{split_name}] {done}/{total} ({100*done/total:.0f}%) — "
                f"ok={success} fail={fail} — "
                f"avg={avg_t:.1f}s/circ — "
                f"elapsed={timedelta(seconds=int(elapsed))} — "
                f"ETA total={timedelta(seconds=int(eta_total))}"
            )
            # aviso si ETA es muy alto
            if done == milestone and eta_total > ETA_WARNING_HOURS * 3600:
                log.warning(
                    f"⚠ AVISO: ETA estimado ({timedelta(seconds=int(eta_total))}) "
                    f"supera {ETA_WARNING_HOURS}h. "
                    f"Considera reducir N_TRAIN/N_TEST o parar con Ctrl+C."
                )

            # Guardar checkpoint incremental para no perder todo el trabajo
            # si el proceso crashea entre milestones
            try:
                save_results(results, split_name, checkpoint=True)
            except Exception as e:
                log.warning(
                    f"[{split_name}] No se pudo guardar checkpoint: {e}"
                )

    pbar.close()

    t_total = time.time() - t_start
    log.info(
        f"[{split_name}] COMPLETADO en {timedelta(seconds=int(t_total))} — "
        f"ok={success}/{total} — fail={fail}/{total}"
    )
    return results


def save_results(results, split_name, checkpoint=False):
    """Guarda circuitos y metricas a disco.

    Args:
        results: Lista de resultados de generacion de circuitos.
        split_name: Nombre del split (train/test).
        checkpoint: Si es True, guarda en un archivo temporal de checkpoint
                    ({split_name}_circuits_checkpoint.pkl) que se sobrescribe
                    en cada llamada. Si es False, guarda en la ruta definitiva.

    Cuando checkpoint=True, tambien guarda los resultados completos
    en {split_name}_results_checkpoint.pkl para permitir reanudacion.
    """
    circuits = []
    metrics_rows = []

    for r in sorted(results, key=lambda x: x["idx"]):
        if r["circ_bytes"] is not None:
            circ = pickle.loads(r["circ_bytes"])
            circuits.append((circ, r["label"]))
        metrics_rows.append(
            {
                "idx": r["idx"],
                "error": r["error"] or "",
                "time_s": round(r["time"], 2),
                **(r["metrics"] if r["metrics"] else {}),
            }
        )

    if checkpoint:
        pkl_path = OUTPUT_DIR / f"{split_name}_circuits_checkpoint.pkl"
        csv_path = OUTPUT_DIR / f"metrics_{split_name}_checkpoint.csv"
        results_path = OUTPUT_DIR / f"{split_name}_results_checkpoint.pkl"
    else:
        pkl_path = OUTPUT_DIR / f"{split_name}_circuits.pkl"
        csv_path = OUTPUT_DIR / f"metrics_{split_name}.csv"

    with open(pkl_path, "wb") as f:
        pickle.dump(circuits, f, protocol=pickle.HIGHEST_PROTOCOL)

    if checkpoint:
        # Guardar resultados completos para permitir reanudacion
        with open(results_path, "wb") as f:
            pickle.dump(results, f, protocol=pickle.HIGHEST_PROTOCOL)
        log.debug(
            f"Checkpoint guardado: {pkl_path} ({len(circuits)} circuitos)"
        )
    else:
        log.info(f"Circuitos guardados: {pkl_path} ({len(circuits)} circuitos)")

    df = pd.DataFrame(metrics_rows)
    df.to_csv(csv_path, index=False)

    if checkpoint:
        log.debug(f"Metricas checkpoint guardadas: {csv_path}")
    else:
        log.info(f"Metricas guardadas: {csv_path}")

    return circuits, df


def load_checkpoint(split_name):
    """Carga resultados de checkpoint para un split si existen.

    Args:
        split_name: Nombre del split (train/test).

    Returns:
        Tuple (results, completed_indices):
            results: Lista de resultados previos (vacia si no hay checkpoint).
            completed_indices: Set de indices ya procesados (vacio si no hay).
    """
    results_path = OUTPUT_DIR / f"{split_name}_results_checkpoint.pkl"

    if not results_path.exists():
        log.info(f"[{split_name}] No se encontro checkpoint. Empezando desde cero.")
        return [], set()

    log.info(f"[{split_name}] Cargando checkpoint: {results_path}")
    with open(results_path, "rb") as f:
        results = pickle.load(f)

    completed_indices = {r["idx"] for r in results}
    n_ok = sum(1 for r in results if r["error"] is None)
    n_fail = sum(1 for r in results if r["error"] is not None)
    log.info(
        f"[{split_name}] Checkpoint cargado: {len(results)} circuitos "
        f"(ok={n_ok}, fail={n_fail})."
    )

    return results, completed_indices


def print_summary(df, split_name):
    ok = df[df["error"] == ""]
    if ok.empty:
        log.warning(f"[{split_name}] No hay circuitos exitosos.")
        return
    print(f"\n{'='*60}")
    print(f"RESUMEN {split_name.upper()} ({len(ok)}/{len(df)} exitosos)")
    print(f"  Prof. secuencial — min: {ok['depth_sequential'].min():.0f}  "
          f"max: {ok['depth_sequential'].max():.0f}  media: {ok['depth_sequential'].mean():.1f}")
    print(f"  Prof. paralela   — min: {ok['depth_parallel'].min():.0f}  "
          f"max: {ok['depth_parallel'].max():.0f}  media: {ok['depth_parallel'].mean():.1f}")
    print(f"  Qubits           — min: {ok['n_qubits'].min():.0f}  "
          f"max: {ok['n_qubits'].max():.0f}  media: {ok['n_qubits'].mean():.1f}")
    print(f"  Puertas 2-qubit  — min: {ok['n_2qubit_gates'].min():.0f}  "
          f"max: {ok['n_2qubit_gates'].max():.0f}  media: {ok['n_2qubit_gates'].mean():.1f}")
    print(f"  Puertas totales  — min: {ok['n_gates_total'].min():.0f}  "
          f"max: {ok['n_gates_total'].max():.0f}  media: {ok['n_gates_total'].mean():.1f}")
    print(f"  Tiempo/circ      — media: {ok['time_s'].mean():.1f}s  "
          f"max: {ok['time_s'].max():.1f}s")
    if "n_sentences_used" in ok.columns:
        reduced = ok[ok["n_sentences_used"] < MAX_SENTENCES]
        if not reduced.empty:
            print(f"  Reducidos        — {len(reduced)} circuitos generados con menos frases"
                  f" (min: {int(reduced['n_sentences_used'].min())} frases)")


def plot_histograms(df_train, df_test):
    """Genera histogramas de las metricas mas relevantes de los circuitos."""
    ok_train = df_train[df_train["n_qubits"].notna()].copy()
    ok_test = df_test[df_test["n_qubits"].notna()].copy()

    metrics = [
        ("n_qubits", "No de qubits"),
        ("depth_parallel", "Profundidad paralela"),
        ("n_gates_total", "Puertas totales"),
        ("n_2qubit_gates", "Puertas 2-qubit"),
        ("time_s", "Tiempo (s)"),
    ]

    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    axes = axes.flatten()

    for i, (col, label) in enumerate(metrics):
        ax = axes[i]
        vals_train = ok_train[col].dropna()
        vals_test = ok_test[col].dropna()
        all_vals = pd.concat([vals_train, vals_test])
        if all_vals.empty:
            ax.set_visible(False)
            continue
        lo, hi = all_vals.min(), all_vals.max()
        bins = min(30, max(5, int(hi - lo) + 1))
        if len(vals_train):
            ax.hist(vals_train, bins=bins, alpha=0.7, label=f"train ({len(vals_train)})")
        if len(vals_test):
            ax.hist(vals_test, bins=bins, alpha=0.7, label=f"test ({len(vals_test)})")
        ax.set_xlabel(label)
        ax.set_ylabel("Circuitos")
        ax.legend(fontsize=8)

    # Ultimo panel: tasa de exito
    ax = axes[-1]
    ok_tr = len(ok_train)
    fail_tr = len(df_train) - ok_tr
    ok_te = len(ok_test)
    fail_te = len(df_test) - ok_te
    x = [0, 1]
    w = 0.35
    ax.bar([v - w/2 for v in x], [ok_tr, ok_te], w, label="OK", color="#4CAF50")
    ax.bar([v + w/2 for v in x], [fail_tr, fail_te], w, label="Fallo", color="#F44336")
    ax.set_xticks(x)
    ax.set_xticklabels(["Train", "Test"])
    ax.set_ylabel("Circuitos")
    ax.set_xlabel("Exito / Fallo")
    ax.legend(fontsize=8)

    n_total = len(df_train) + len(df_test)
    n_ok = ok_tr + ok_te
    fig.suptitle(
        f"Metricas de circuitos generados  —  "
        f"{n_ok}/{n_total} exitosos ({100*n_ok/n_total:.0f}%)\n"
        f"MAX_SENTENCES={MAX_SENTENCES}  MIN_NOUN_FREQ={MIN_NOUN_FREQ}  "
        f"OB_MAP={{N:{OB_MAP_N}, T:{OB_MAP_T}}}  N_LAYERS={N_LAYERS}",
        fontsize=11,
    )
    fig.tight_layout()
    fig_path = OUTPUT_DIR / "circuit_histograms.png"
    fig.savefig(fig_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info(f"Histogramas guardados: {fig_path}")


def main(resume=False):
    global OUTPUT_DIR

    t_global = time.time()
    start_dt = datetime.now()

    random.seed(SEED)
    np.random.seed(SEED)

    # Cargar datos primero (puede ajustar N_TRAIN/N_TEST si exceden el dataset)
    train_items, test_items = load_and_prepare_data()

    # Construir tag con N_TRAIN/N_TEST ya ajustados (o detectar dir existente si --resume)
    if resume:
        ds_prefix = {"imdb": "", "mc": "mc_", "mc_discocirc": "mcd_", "imdb_fixed": "imdbf_"}[DATASET]
        existing = _find_resume_dir(LOCAL_CIRCUITS, ds_prefix)
        if existing:
            OUTPUT_DIR = existing
            log.info(f"Modo resume: reanudando en {OUTPUT_DIR}")
        else:
            _RUN_TAG, OUTPUT_DIR = _build_run_tag()
            log.warning(
                "Modo resume sin checkpoint previo. Empezando desde cero."
            )
    else:
        _RUN_TAG, OUTPUT_DIR = _build_run_tag()

    print("=" * 70)
    print("GENERATE_CIRCUITS.PY — Generacion de circuitos DisCoCirc")
    print("=" * 70)

    gpu_name, vram_gb = _gpu_info()
    print(f"  Inicio:          {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Dataset:         {DATASET}")
    print(f"  GPU:             {gpu_name or 'no detectada en main (workers pueden usar CUDA)'}")
    if gpu_name:
        print(f"  VRAM total:      {vram_gb:.1f} GB")
    print(f"  N_TRAIN:         {N_TRAIN}")
    print(f"  N_TEST:          {N_TEST}")
    print(f"  MAX_SENTENCES:   {MAX_SENTENCES}")
    print(f"  MIN_NOUN_FREQ:   {MIN_NOUN_FREQ}")
    print(f"  N_LAYERS:        {N_LAYERS}")
    print(f"  OB_MAP:          {{N: {OB_MAP_N}, T: {OB_MAP_T}}}")
    print(f"  N_WORKERS:       {N_WORKERS}")
    print(f"  V_W2V:           {V_W2V}  (→ n_single_qubit_params={V_W2V})")
    if N_VERB_PARAMS > 0:
        print(f"  N_VERB_PARAMS:   {N_VERB_PARAMS}  (cajas multi-qubit)")
    mq_str = f"{MAX_QUBITS}  (state vector ~ {2**MAX_QUBITS * 16 / 1e9:.1f} GB)" if MAX_QUBITS else "None (sin limite)"
    print(f"  MAX_QUBITS:      {mq_str}")
    if N_WORKERS >= 2:
        est_ram = N_WORKERS * 3.5
        est_vram = N_WORKERS * 1.8
        print(f"  RAM estimada:    ~{est_ram:.0f} GB ({N_WORKERS} × ~3.5 GB)")
        if gpu_name:
            print(f"  VRAM estimada:   ~{est_vram:.1f} GB ({N_WORKERS} × ~1.8 GB)")
            if est_vram > vram_gb * 0.85:
                log.warning(
                    f"⚠ VRAM estimada ({est_vram:.1f} GB) cerca del limite "
                    f"({vram_gb:.1f} GB). Considera reducir N_WORKERS."
                )
    print(f"  OUTPUT_DIR:      {OUTPUT_DIR.resolve()}")
    if USE_LOCAL:
        print(f"  (almacenamiento local)")
    print(f"  SEED:            {SEED}")
    print("=" * 70)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    # Guardar config para reproducibilidad
    config = {
        "dataset": DATASET,
        "seed": SEED,
        "n_train": N_TRAIN,
        "n_test": N_TEST,
        "max_sentences": MAX_SENTENCES,
        "min_noun_freq": MIN_NOUN_FREQ,
        "max_qubits": MAX_QUBITS,
        "n_layers": N_LAYERS,
        "ob_map_n": OB_MAP_N,
        "ob_map_t": OB_MAP_T,
        "n_workers": N_WORKERS,
        "v_word2vec": V_W2V,
        "n_verb_params": N_VERB_PARAMS,
        "gpu": gpu_name,
        "vram_gb": round(vram_gb, 1) if gpu_name else None,
        "start_time": start_dt.isoformat(),
    }
    with open(OUTPUT_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    # --- Inicializar parser & reader ---
    pool = None
    if N_WORKERS >= 2:
        log.info(f"Creando pool de {N_WORKERS} workers (cada uno carga Maverick + DepCCG)...")
        pool = mp.Pool(N_WORKERS, initializer=_init_worker, initargs=(_worker_config(),),
                       maxtasksperchild=1)
        # Forzar warm-up: enviar tareas dummy para que los workers inicialicen
        log.info("Esperando a que los workers carguen modelos...")
        gpu_reports = list(pool.imap(_warmup_noop, range(N_WORKERS)))
        log.info("Pool listo — workers inicializados.")
        # Reportar GPU de los workers
        gpu_set = set(gpu_reports)
        for g in gpu_set:
            log.info(f"  Worker: {g}")
    else:
        log.info("Modo secuencial: inicializando parser y Maverick en proceso principal...")
        _init_worker(_worker_config())
        log.info("Parser y Maverick listos.")

    # --- Cargar checkpoints si se reanuda ---
    if resume:
        prev_train, _train_completed = load_checkpoint("train")
        prev_test, _test_completed = load_checkpoint("test")
    else:
        prev_train, prev_test = [], []

    # --- Generar circuitos ---
    train_results = list(generate_batch(
        train_items, "Train", "train", pool, previous_results=prev_train
    ))
    test_results = list(generate_batch(
        test_items, "Test", "test", pool, previous_results=prev_test
    ))

    if pool:
        pool.close()
        pool.join()

    # --- Guardar ---
    _, df_train = save_results(train_results, "train")
    _, df_test = save_results(test_results, "test")

    # --- Limpiar archivos de checkpoint tras finalizar con exito ---
    for split_name in ("train", "test"):
        for suffix in (
            "_circuits_checkpoint.pkl",
            "_metrics_checkpoint.csv",
            "_results_checkpoint.pkl",
        ):
            cp_path = OUTPUT_DIR / f"{split_name}{suffix}"
            if cp_path.exists():
                cp_path.unlink()
                log.debug(f"Checkpoint eliminado: {cp_path}")

    # --- Resumen e histogramas ---
    print_summary(df_train, "train")
    print_summary(df_test, "test")
    plot_histograms(df_train, df_test)

    t_total = time.time() - t_global
    print(f"\n{'='*70}")
    print(f"TIEMPO TOTAL: {timedelta(seconds=int(t_total))}")
    print(f"Fin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Archivos en: {OUTPUT_DIR.resolve()}")
    print("=" * 70)


def generate_and_save(config, resume=False) -> None:
    """Genera circuitos DisCoCirc usando un objeto DisCoCircConfig.

    Configura las variables globales del modulo desde el objeto Config
    y ejecuta el pipeline de generacion. Pensado para ser llamado desde
    main.py.

    Args:
        config: Objeto DisCoCircConfig con los parametros de generacion.
        resume: Si es True, busca el directorio mas reciente con checkpoints
                y reanuda desde ahi en lugar de crear uno nuevo.
    """
    global DATASET, SEED, N_TRAIN, N_TEST, MAX_SENTENCES, MIN_NOUN_FREQ
    global N_LAYERS, OB_MAP_N, OB_MAP_T, MAX_QUBITS, N_WORKERS, USE_LOCAL
    global V_W2V, N_VERB_PARAMS

    DATASET = config.dataset
    SEED = config.seed
    N_TRAIN = config.n_train if config.n_train is not None else N_TRAIN
    N_TEST = config.n_test if config.n_test is not None else N_TEST
    MAX_SENTENCES = config.max_sentences
    MIN_NOUN_FREQ = config.min_noun_freq
    N_LAYERS = config.n_layers
    OB_MAP_N = config.ob_map_n
    OB_MAP_T = config.ob_map_t
    MAX_QUBITS = config.max_qubits
    N_WORKERS = config.n_workers
    V_W2V = config.v_word2vec
    N_VERB_PARAMS = config.n_verb_params

    # Usar directorio de circuitos del config
    global OUTPUT_DIR
    circuits_base = Path(config.circuits_dir)
    ds_prefix = {"imdb": "", "mc": "mc_", "mc_discocirc": "mcd_", "imdb_fixed": "imdbf_"}[DATASET]

    if resume:
        existing = _find_resume_dir(circuits_base, ds_prefix)
        if existing:
            OUTPUT_DIR = existing
            log.info(f"Modo resume: reanudando en {OUTPUT_DIR}")
        else:
            # Fallback: crear directorio nuevo
            nmax = f"_nmax{MAX_QUBITS}" if MAX_QUBITS else ""
            tag = (
                f"{ds_prefix}{datetime.now().strftime('%H%M_%d%m%y')}"
                f"_r{N_TRAIN}_f{MAX_SENTENCES}_mnf{MIN_NOUN_FREQ}{nmax}"
            )
            OUTPUT_DIR = circuits_base / tag
            log.warning(
                "Modo resume sin checkpoint previo. "
                f"Creando nuevo directorio: {OUTPUT_DIR}"
            )
    else:
        nmax = f"_nmax{MAX_QUBITS}" if MAX_QUBITS else ""
        tag = (
            f"{ds_prefix}{datetime.now().strftime('%H%M_%d%m%y')}"
            f"_r{N_TRAIN}_f{MAX_SENTENCES}_mnf{MIN_NOUN_FREQ}{nmax}"
        )
        OUTPUT_DIR = circuits_base / tag

    if N_WORKERS >= 2:
        mp.set_start_method("spawn", force=True)
    main(resume=resume)


if __name__ == "__main__":
    _ask_config()

    # Parsear --resume de linea de comandos
    resume = "--resume" in sys.argv

    if resume:
        ds_prefix = {"imdb": "", "mc": "mc_", "mc_discocirc": "mcd_", "imdb_fixed": "imdbf_"}[DATASET]
        existing = _find_resume_dir(LOCAL_CIRCUITS, ds_prefix)
        if existing:
            log.info(
                f"Modo resume: se reanudara en directorio existente "
                f"(detectado por main())"
            )
        else:
            log.warning(
                "Modo resume pero no se encontro directorio con checkpoints. "
                "Se creara uno nuevo en main()."
            )

    if N_WORKERS >= 2:
        mp.set_start_method("spawn", force=True)
    main(resume=resume)
