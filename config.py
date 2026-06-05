"""
Modulo de configuracion para el modelo DisCoCirc.

Define constantes, valores por defecto y una dataclass DisCoCircConfig
que centraliza todos los hiperparametros del pipeline, siguiendo el
mismo patron que SASQuaTCh/config.py.
"""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import Optional


# ──────────────────────────────────────────────
#  Constantes globales (valores por defecto)
# ──────────────────────────────────────────────

SEED: int = 69
"""Semilla global para reproducibilidad (misma que DisCoCirc original)."""

V_WORD2VEC: int = 8
"""Dimension de los embeddings de Word2Vec (CBOW). Alineado con SASQuaTCh."""

N_LAYERS: int = 1
"""Numero de capas en el Sim4Ansatz (mismo que DisCoCirc original)."""

OB_MAP_N: int = 1
"""Qubits por tipo noun en el mapeo de objetos."""

OB_MAP_T: int = 1
"""Qubits por tipo text en el mapeo de objetos."""

MAX_SENTENCES: int = 5
"""Maximo de frases por review para generar circuitos DisCoCirc."""

MIN_NOUN_FREQ: int = 1
"""Frecuencia minima de un sustantivo para crear tipo atomico."""

N_WORKERS: int = 3
"""Numero de workers para generacion de circuitos con multiprocessing."""

LR: float = 1e-3
"""Learning rate inicial."""

BATCH_SIZE: int = 10
"""Tamano de batch para entrenamiento."""

EPOCHS: int = 200
"""Numero maximo de epocas de entrenamiento (alineado con SASQuaTCh)."""

PATIENCE: int = 50
"""Paciencia para early stopping (epocas sin mejora en dev loss). Alineado con SASQuaTCh."""

WEIGHT_DECAY: float = 1e-3
"""Weight decay (regularizacion L2) para AdamW."""

DEV_SPLIT: float = 0.15
"""Fraccion del conjunto de entrenamiento para validacion. Alineado con SASQuaTCh."""

SCHEDULER_TYPE: str = "cosine"
"""Tipo de scheduler: 'plateau' (ReduceLROnPlateau) o 'cosine' (CosineAnnealingWarmRestarts)."""

SCHEDULER_FACTOR: float = 0.01
"""Factor de reduccion del scheduler o eta_min relativo para cosine."""

SCHEDULER_PATIENCE: int = 10
"""Paciencia del scheduler ReduceLROnPlateau."""

T_0: int = 20
"""T_0 para CosineAnnealingWarmRestarts: epocas del primer ciclo."""

T_MULT: int = 2
"""T_mult para CosineAnnealingWarmRestarts: factor multiplicativo por ciclo."""

DIFF_METHOD: str = "backprop"
"""Metodo de diferenciacion de PennyLane: 'backprop', 'parameter-shift' o 'best'."""

BACKEND: str = "default.qubit"
"""Backend de dispositivo PennyLane."""

W2V_MODE: str = "none"
"""Modo Word2Vec: 'none', 'nouns_fixed', 'all_init', 'fanin_only'."""

INIT_SCALE: float = 0.01
"""Escala para inicializacion near-identity (Uniform(-scale, scale))."""

N_VERB_PARAMS: int = 0
"""Numero de parametros para cajas multi-qubit (verbos, etc.);
0 = usa el valor por defecto de Sim4Ansatz (3*n_qubits-1 por capa)."""

# Directorios del proyecto
_PROJECT_DIR: str = os.path.dirname(os.path.abspath(__file__))
"""Directorio raiz del proyecto DisCoCirc."""

_BASE_DIR: str = os.path.dirname(_PROJECT_DIR)
"""Directorio raiz del TFM (padre de DisCoCirc y SASQuaTCh)."""

# Directorios locales (fuera de OneDrive, para no saturar espacio en nube)
_LOCAL_BASE: Path = Path(r"C:\TFM")
_LOCAL_BASE.mkdir(parents=True, exist_ok=True)

SASQUATCH_DATASETS: str = os.path.join(_BASE_DIR, "SASQuaTCh", "datasets")
"""Directorio de datasets de SASQuaTCh (compartido para MC)."""

DATASET_DIR: str = SASQUATCH_DATASETS
"""Directorio raiz para datasets (usa los de SASQuaTCh por defecto)."""

RESULTS_DIR: str = str(_LOCAL_BASE / "results_discocirc")
"""Directorio raiz para resultados de entrenamiento (local, C:\\TFM\\)"""

WORD2VEC_DIR: str = str(_LOCAL_BASE / "word2vec")
"""Directorio para guardar modelos Word2Vec (local, C:\\TFM\\)"""

CIRCUITS_DIR: str = str(_LOCAL_BASE / "circuits_discocirc")
"""Directorio para guardar circuitos pre-generados (local, C:\\TFM\\)"""


# ──────────────────────────────────────────────
#  Dataclass de configuracion
# ──────────────────────────────────────────────


@dataclass
class DisCoCircConfig:
    """Configuracion completa del pipeline de entrenamiento DisCoCirc.

    Todos los campos tienen valores por defecto definidos en las constantes
    del modulo. Se puede instanciar directamente o mediante ``from_args()``.
    """

    # Reproducibilidad
    seed: int = SEED

    # Dataset
    dataset: str = "mc"                     # "mc" | "imdb"
    n_train: Optional[int] = None           # None = todos los circuitos
    n_test: Optional[int] = None
    dev_split: float = DEV_SPLIT

    # Generacion de circuitos
    max_sentences: int = MAX_SENTENCES
    min_noun_freq: int = MIN_NOUN_FREQ
    n_layers: int = N_LAYERS
    ob_map_n: int = OB_MAP_N                # qubits por tipo noun
    ob_map_t: int = OB_MAP_T                # qubits por tipo text
    max_qubits: Optional[int] = None        # limite de qubits, None = sin limite
    n_workers: int = N_WORKERS

    # Word2Vec Angle Encoding
    v_word2vec: int = V_WORD2VEC            # dimension Word2Vec, misma que SASQuaTCh
    w2v_mode: str = W2V_MODE                # "none", "nouns_fixed", "all_init", "fanin_only"
    init_scale: float = INIT_SCALE          # escala para near-identity init

    # Control de parametros del ansatz
    n_verb_params: int = N_VERB_PARAMS      # 0 = default Sim4Ansatz; >0 = fijo para multi-qubit

    # Entrenamiento
    batch_size: int = BATCH_SIZE
    epochs: int = EPOCHS                    # alineado con SASQuaTCh
    lr: float = LR
    weight_decay: float = WEIGHT_DECAY
    patience: int = PATIENCE                # alineado con SASQuaTCh
    scheduler_type: str = SCHEDULER_TYPE    # "cosine" | "plateau"
    scheduler_factor: float = SCHEDULER_FACTOR
    scheduler_patience: int = SCHEDULER_PATIENCE
    T_0: int = T_0
    T_mult: int = T_MULT

    # Backend
    diff_method: str = DIFF_METHOD
    backend: str = BACKEND

    # Directorios
    dataset_dir: str = DATASET_DIR          # apunta a SASQuaTCh/datasets por defecto
    results_dir: str = RESULTS_DIR
    word2vec_dir: str = WORD2VEC_DIR
    circuits_dir: str = CIRCUITS_DIR

    # Internos (se rellenan durante la ejecucion)
    run_tag: str = ""
    """Identificador unico de la ejecucion."""
    results_path: str = ""
    """Ruta completa al directorio de resultados de esta ejecucion."""

    # ── Propiedades derivadas ─────────────────

    @property
    def max_features(self) -> int:
        """No aplica directamente a DisCoCirc (no hay amplitude encoding fijo).
        Devuelve 0 como marcador de 'no aplica'.
        """
        return 0

    @property
    def n_qubits_data(self) -> float:
        """Numero medio de qubits de datos. Se calcula tras generar los circuitos.
        Devuelve 0 como valor por defecto (placeholder).
        """
        return 0.0

    # ── Metodos ────────────────────────────────

    @staticmethod
    def from_args(argv: Optional[list[str]] = None) -> "DisCoCircConfig":
        """Construye un DisCoCircConfig desde argumentos de linea de comandos.

        Si no se pasan argumentos, se usa ``sys.argv[1:]``.

        Args:
            argv: Lista de argumentos (None = usar sys.argv[1:]).

        Returns:
            DisCoCircConfig con los valores parseados.
        """
        parser = argparse.ArgumentParser(
            description="DisCoCirc — Quantum Language Model Training"
        )

        # Dataset
        parser.add_argument("--dataset", choices=["mc", "imdb", "imdb_fixed"], default="mc")

        # Submuestreo
        parser.add_argument("--n-train", type=int, default=None,
                            help="Numero de circuitos de train (None = todos)")
        parser.add_argument("--n-test", type=int, default=None,
                            help="Numero de circuitos de test (None = todos)")

        # Generacion de circuitos
        parser.add_argument("--max-sentences", type=int, default=MAX_SENTENCES,
                            help="Maximo de frases por review")
        parser.add_argument("--min-noun-freq", type=int, default=MIN_NOUN_FREQ,
                            help="Frecuencia minima de sustantivo para tipo atomico")
        parser.add_argument("--n-layers", type=int, default=N_LAYERS,
                            help="Numero de capas en Sim4Ansatz")
        parser.add_argument("--ob-map-n", type=int, default=OB_MAP_N,
                            help="Qubits por tipo noun")
        parser.add_argument("--ob-map-t", type=int, default=OB_MAP_T,
                            help="Qubits por tipo text")
        parser.add_argument("--max-qubits", type=int, default=None,
                            help="Limite de qubits (None = sin limite)")

        # Word2Vec
        parser.add_argument("--w2v-mode",
                            choices=["none", "nouns_fixed", "all_init", "fanin_only"],
                            default=W2V_MODE,
                            help="Modo de inicializacion Word2Vec")
        parser.add_argument("--v-word2vec", type=int, default=V_WORD2VEC,
                            help="Dimension de embeddings Word2Vec")
        parser.add_argument("--n-verb-params", type=int, default=N_VERB_PARAMS,
                            help="Params para cajas multi-qubit (0 = default Sim4Ansatz)")

        # Entrenamiento
        parser.add_argument("--circuits-dir", type=str, default=None,
                            help="Directorio de circuitos pre-generados (None = usa CIRCUITS_DIR)")
        parser.add_argument("--epochs", type=int, default=EPOCHS)
        parser.add_argument("--lr", type=float, default=LR)
        parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
        parser.add_argument("--patience", type=int, default=PATIENCE,
                            help="Early stopping patience")
        parser.add_argument("--scheduler", choices=["cosine", "plateau"],
                            default=SCHEDULER_TYPE,
                            help="Tipo de scheduler: cosine o plateau")
        parser.add_argument("--T-0", type=int, default=T_0,
                            help="T_0 para CosineAnnealingWarmRestarts")
        parser.add_argument("--T-mult", type=int, default=T_MULT,
                            help="T_mult para CosineAnnealingWarmRestarts")
        parser.add_argument("--seed", type=int, default=SEED)

        args = parser.parse_args(argv)

        cfg = DisCoCircConfig(
            seed=args.seed,
            dataset=args.dataset,
            n_train=args.n_train,
            n_test=args.n_test,
            max_sentences=args.max_sentences,
            min_noun_freq=args.min_noun_freq,
            n_layers=args.n_layers,
            ob_map_n=args.ob_map_n,
            ob_map_t=args.ob_map_t,
            max_qubits=args.max_qubits,
            w2v_mode=args.w2v_mode,
            v_word2vec=args.v_word2vec,
            epochs=args.epochs,
            lr=args.lr,
            batch_size=args.batch_size,
            patience=args.patience,
            scheduler_type=args.scheduler,
            T_0=args.T_0,
            T_mult=args.T_mult,
            n_verb_params=args.n_verb_params,
        )

        if args.circuits_dir is not None:
            cfg.circuits_dir = args.circuits_dir

        return cfg

    def to_dict(self) -> dict:
        """Convierte la configuracion a diccionario (para logging y serializacion)."""
        return asdict(self)

    def save(self, path: str) -> None:
        """Guarda la configuracion como JSON.

        Args:
            path: Ruta al archivo JSON de salida.
        """
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def load(path: str) -> "DisCoCircConfig":
        """Carga una configuracion desde un archivo JSON.

        Args:
            path: Ruta al archivo JSON.

        Returns:
            DisCoCircConfig con los valores cargados.
        """
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return DisCoCircConfig(**data)
