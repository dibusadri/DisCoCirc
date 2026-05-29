"""
Word2Vec Angle Encoding para DisCoCirc.

Trabaja en dos etapas:
1. Durante la generacion de circuitos (generate_circuits.py), las cajas del
   diagrama reciben prefijos segun su tipo: NF_ (sustantivo), W2V_ (palabra
   con embedding), FZ_ (congelado).
2. Durante el entrenamiento, este modulo detecta los prefijos en los simbolos
   de PennyLaneModel y aplica el tratamiento Word2Vec correspondiente.

Modos:
  - none: sin prefijos, entrenamiento normal
  - nouns_fixed: prefijo NF_ en sustantivos -> congelados con angulo W2V
  - all_init: prefijo W2V_ en palabras con embedding -> inicializados desde W2V
  - fanin_only: prefijo FZ_ en todo menos fan-in -> congelados con W2V
"""

from __future__ import annotations

import numpy as np
import torch


def identify_word_types(symbols: list[str]) -> dict[str, str]:
    """Clasifica simbolos segun el prefijo asignado durante generacion.

    Args:
        symbols: Lista de nombres de simbolos (strings).

    Returns:
        Dict sym -> type: 'noun' (NF_), 'w2v_word' (W2V_), 'frozen' (FZ_),
        'fan' (contiene 'fan'), 'trainable' (resto).
    """
    types: dict[str, str] = {}
    for sym in symbols:
        sym_str = str(sym).strip()
        if 'fan' in sym_str.lower():
            types[sym_str] = 'fan'
        elif sym_str.startswith('NF_'):
            types[sym_str] = 'noun'
        elif sym_str.startswith('W2V_'):
            types[sym_str] = 'w2v_word'
        elif sym_str.startswith('FZ_'):
            types[sym_str] = 'frozen'
        else:
            types[sym_str] = 'trainable'
    return types


def word2vec_dim_to_angle(w2v_value: float) -> float:
    """Convierte UNA dimension del vector Word2Vec a un angulo.

    Mapea el valor de la dimension a [-pi, pi] via tanh.

    Args:
        w2v_value: Valor de una dimension del vector Word2Vec.

    Returns:
        Angulo en radianes en [-pi, pi].
    """
    return float(np.pi * np.tanh(float(w2v_value)))


def word2vec_to_angle(word: str, w2v_model, dim: int = 0,
                      default_angle: float = 0.0) -> float:
    """Convierte una dimension especifica del vector Word2Vec a un angulo.

    Args:
        word: Palabra a buscar en el modelo Word2Vec.
        w2v_model: Modelo Word2Vec de gensim.
        dim: Indice de la dimension a usar (0..V-1).
        default_angle: Valor por defecto si la palabra no esta en el vocabulario.

    Returns:
        Angulo en radianes en [-pi, pi].
    """
    try:
        vec = w2v_model.wv[word]
        val = float(vec[dim % len(vec)])
        return float(np.pi * np.tanh(val))
    except (KeyError, IndexError):
        return default_angle


def _extract_base_from_prefixed(symbol: str) -> str:
    """Extrae la palabra base de un simbolo con prefijo W2V.

    Ejemplos:
        'NF_man__n_0' -> 'man'
        'W2V_tasty_n_n_5' -> 'tasty'
        'FZ_bakes_n@n_n@n_3' -> 'bakes'
    """
    import re

    # Quitar prefijo
    for prefix in ('NF_', 'W2V_', 'FZ_'):
        if symbol.startswith(prefix):
            symbol = symbol[len(prefix):]
            break

    # Extraer palabra base (antes del primer _ o $)
    base = symbol.split('_')[0].split('$')[0].strip()
    return base


def _extract_dim_index(symbol: str) -> int:
    """Extrae el indice de dimension del sufijo del simbolo.

    Los simbolos de lambeq terminan en '_N' donde N es el indice
    del parametro. Con n_single_qubit_params=V, N va de 0 a V-1.

    Ejemplos:
        'W2V_movie_n_n_0' -> 0
        'W2V_movie_n_n_5' -> 5
        'NF_man__n_3' -> 3
    """
    parts = symbol.rsplit('_', 1)
    if len(parts) == 2 and parts[1].isdigit():
        return int(parts[1])
    return 0


def apply_w2v_init(model, w2v_model, symbol_types, w2v_mode='none',
                   init_scale=0.01):
    """Aplica inicializacion/congelacion Word2Vec al PennyLaneModel.

    Los tipos de simbolo ya vienen determinados por los prefijos asignados
    durante la generacion de circuitos.

    Args:
        model: PennyLaneModel con symbol_weight_map.
        w2v_model: Modelo Word2Vec de gensim.
        symbol_types: Dict symbol -> type (de identify_word_types).
        w2v_mode: 'none', 'nouns_fixed', 'all_init', 'fanin_only'.
        init_scale: Escala para near-identity init en simbolos entrenables.
    """
    if w2v_mode == 'none':
        return

    frozen_count = 0
    w2v_init_count = 0

    for sym, weight in model.symbol_weight_map.items():
        sym_str = str(sym).strip()
        sym_type = symbol_types.get(sym_str, 'trainable')

        if sym_type == 'noun' and w2v_mode in ('nouns_fixed',):
            # Sustantivo fijo: cada dimension W2V va a su propio simbolo
            base = _extract_base_from_prefixed(sym_str)
            dim = _extract_dim_index(sym_str)
            angle = word2vec_to_angle(base, w2v_model, dim=dim)
            with torch.no_grad():
                weight.data.fill_(angle)
            weight.requires_grad = False
            frozen_count += 1

        elif sym_type == 'w2v_word' and w2v_mode in ('all_init',):
            # Palabra inicializada: cada dimension W2V a su simbolo
            base = _extract_base_from_prefixed(sym_str)
            dim = _extract_dim_index(sym_str)
            angle = word2vec_to_angle(base, w2v_model, dim=dim,
                                      default_angle=0.0)
            with torch.no_grad():
                weight.data.fill_(angle)
            w2v_init_count += 1

        elif sym_type == 'frozen' and w2v_mode in ('fanin_only',):
            # Congelado: cada dimension W2V a su simbolo
            base = _extract_base_from_prefixed(sym_str)
            dim = _extract_dim_index(sym_str)
            angle = word2vec_to_angle(base, w2v_model, dim=dim,
                                      default_angle=0.0)
            with torch.no_grad():
                weight.data.fill_(angle)
            weight.requires_grad = False
            frozen_count += 1

        elif sym_type == 'fan':
            # Fan-in siempre entrenable con near-identity init
            if weight.requires_grad:
                with torch.no_grad():
                    weight.data.uniform_(-init_scale, init_scale)

        elif sym_type == 'trainable' and weight.requires_grad:
            # Simbolos sin prefijo: entrenables con near-identity init
            with torch.no_grad():
                weight.data.uniform_(-init_scale, init_scale)

    trainable = sum(1 for w in model.weights if w.requires_grad)
    print(f"  W2V mode={w2v_mode}: {frozen_count} frozen, "
          f"{w2v_init_count} W2V-initialized, {trainable} trainable params")


def get_symbol_metadata(model, symbol_types, w2v_model) -> dict:
    """Devuelve metadatos de cada simbolo para guardar en resultados.

    Args:
        model: PennyLaneModel.
        symbol_types: Dict symbol -> type.
        w2v_model: Modelo Word2Vec de gensim.

    Returns:
        Dict symbol -> {type, value, trainable, has_w2v}.
    """
    metadata: dict = {}
    for sym, weight in model.symbol_weight_map.items():
        sym_str = str(sym).strip()
        sym_type = symbol_types.get(sym_str, 'trainable')
        base = _extract_base_from_prefixed(sym_str) if sym_type != 'trainable' else sym_str
        metadata[sym_str] = {
            'type': sym_type,
            'base_word': base,
            'value': float(weight.item()),
            'trainable': bool(weight.requires_grad),
            'has_w2v': base in w2v_model.wv if hasattr(w2v_model, 'wv') else False,
        }
    return metadata


def compute_symbol_stats(symbol_types: dict, model=None) -> dict:
    """Calcula estadisticas agregadas de tipos de simbolos.

    Args:
        symbol_types: Dict symbol -> type.
        model: PennyLaneModel opcional para verificar requires_grad.

    Returns:
        Dict con conteos: n_nouns, n_w2v_words, n_frozen, n_fan, n_trainable.
    """
    from collections import Counter
    counts = Counter(symbol_types.values())

    # Contar congelados reales (requires_grad=False)
    frozen_real = 0
    if model is not None:
        for sym, weight in model.symbol_weight_map.items():
            if not weight.requires_grad:
                frozen_real += 1

    return {
        'n_nouns': counts.get('noun', 0),
        'n_w2v_words': counts.get('w2v_word', 0),
        'n_frozen_actual': frozen_real,
        'n_fan': counts.get('fan', 0),
        'n_trainable': counts.get('trainable', 0),
        'n_total': len(symbol_types),
    }
