"""
w2v_encoding.py — Word2Vec Angle Encoding para DisCoCirc.

Proporciona funciones para mapear vectores Word2Vec a angulos de rotacion
y aplicarlos como inicializacion/congelacion de parametros en un
PennyLaneModel de lambeq.

Modos soportados:
  - ``none``:          No usar Word2Vec (inicializacion normal near-identity).
  - ``nouns_fixed``:   Sustantivos FIJOS con valor Word2Vec, resto entrenable.
  - ``all_init``:      TODOS los simbolos INICIALIZADOS desde Word2Vec (entrenables).
  - ``fanin_only``:    SOLO fan-in entrenable, resto FIJO desde Word2Vec.
"""

from __future__ import annotations

import re

import numpy as np


def _extract_base_word(symbol: str) -> str:
    """Extrae la palabra base de un simbolo compuesto de lambeq.

    Los simbolos compuestos de DisCoCirc tienen formato de tipo CCG
    anadido por lambeq, como ``algorithms__n_0``, ``complex_n_n_0``
    o ``bakes$_{bottom}$_n@n_n@n_0``. Los simbolos simples son
    directamente la palabra (``man``, ``bake``). Los fan-in contienen
    ``fan\\ in`` y se preservan tal cual.

    Args:
        symbol: Simbolo (simple o compuesto).

    Returns:
        Palabra base para POS tagging.

    Examples:
        >>> _extract_base_word('algorithms__n_0')
        'algorithms'
        >>> _extract_base_word('complex_n_n_0')
        'complex'
        >>> _extract_base_word('bakes$_{bottom}$_n@n_n@n_0')
        'bakes'
        >>> _extract_base_word('fan\\\\ in_n@n@n@n@n_t_0')
        'fan\\\\ in'
        >>> _extract_base_word('man')
        'man'
    """
    # Si contiene 'fan', es el fan-in (preservar tal cual)
    if 'fan' in symbol.lower():
        return symbol

    # Eliminar decoracion LaTeX de DisCoCirc: $_{bottom}$ y $_{top}$
    cleaned = re.sub(r'\$_\{(?:bottom|top)\}\$', '', symbol)

    # Extraer palabra base antes de la anotacion de tipo CCG.
    # Patrones de tipo: _n_0, __n_0, _n_n_0, _n@n_n@n_0, _n_n_0, etc.
    # La anotacion siempre termina en _\d+
    match = re.match(r'^(.+?)(?:__?)([a-z@]+(?:_[a-z@]+)*)_(\d+)$', cleaned)
    if match:
        return match.group(1)

    # Si no coincide con el patron compuesto, devolver tal cual
    return cleaned


def _ensure_nltk_data() -> None:
    """Asegura que los datos de NLTK (POS tagger) estan disponibles."""
    import nltk
    try:
        nltk.data.find("taggers/averaged_perceptron_tagger_eng")
    except LookupError:
        try:
            nltk.data.find("taggers/averaged_perceptron_tagger")
        except LookupError:
            nltk.download("averaged_perceptron_tagger", quiet=True)


def identify_word_types(symbols: list) -> dict[str, str]:
    """Identifica el tipo gramatical de cada simbolo usando NLTK POS tagging.

    Args:
        symbols: Lista de simbolos (str o lambeq.Symbol).

    Returns:
        Dict ``symbol_name -> type``, donde type es uno de:
        ``'noun'``, ``'verb'``, ``'adj'``, ``'function'``, ``'fan'``.
    """
    _ensure_nltk_data()
    import nltk

    # Convertir Symbol objects a strings si es necesario (lambeq >= 0.5.0)
    str_symbols = [str(s) if not isinstance(s, str) else s for s in symbols]

    types: dict[str, str] = {}
    for sym in str_symbols:
        if "fan" in sym.lower():
            types[sym] = "fan"
            continue
        # Extraer palabra base del simbolo compuesto de lambeq
        # (ej: 'man_RY_0' -> 'man') para POS tagging correcto
        base_word = _extract_base_word(sym)
        # Usar POS tagging de NLTK sobre la palabra base
        tag = nltk.pos_tag([base_word])[0][1]
        if tag.startswith("NN"):       # NN, NNS, NNP, NNPS
            types[sym] = "noun"
        elif tag.startswith("VB"):     # VB, VBD, VBG, VBN, VBP, VBZ
            types[sym] = "verb"
        elif tag.startswith("JJ"):     # JJ, JJR, JJS
            types[sym] = "adj"
        else:
            types[sym] = "function"    # preposiciones, determinantes, etc.
    return types


def word2vec_to_angle(
    word: str,
    w2v_model,
    default_angle: float = 0.0,
) -> float:
    """Convierte un vector Word2Vec a un angulo de rotacion (escalar).

    Estrategia: usar la norma L2 del vector como magnitud, mapeada a
    [-pi, pi] mediante ``pi * tanh(norm / 3)``.

    Args:
        word: Palabra a buscar en el modelo Word2Vec.
        w2v_model: Modelo Word2Vec de gensim con atributo ``.wv``.
        default_angle: Valor a devolver si la palabra no esta en el vocabulario.

    Returns:
        Angulo en radianes como float.
    """
    try:
        vec = w2v_model.wv[word]
        norm = float(np.linalg.norm(vec))
        # Mapear a [-pi, pi]: norma tipica ~1-3 para vectores Word2Vec
        angle = np.pi * np.tanh(norm / 3.0)
        return float(angle)
    except KeyError:
        return default_angle


def apply_w2v_init(
    model,
    w2v_model,
    symbol_types: dict[str, str],
    w2v_mode: str = "none",
    init_scale: float = 0.01,
) -> None:
    """Aplica la inicializacion/congelacion Word2Vec a un PennyLaneModel.

    Modifica ``model.weights`` in-place, ajustando valores y ``requires_grad``
    segun el modo especificado.

    Args:
        model: PennyLaneModel ya creado con ``from_diagrams()``.
        w2v_model: Modelo Word2Vec de gensim.
        symbol_types: Dict ``symbol -> type`` (de ``identify_word_types``).
        w2v_mode: Modo de inicializacion:
            ``'none'``, ``'nouns_fixed'``, ``'all_init'``, ``'fanin_only'``.
        init_scale: Escala para near-identity init en simbolos entrenables.
    """
    import torch

    if w2v_mode == "none":
        return

    frozen_count = 0
    w2v_init_count = 0

    for sym, weight in model.symbol_weight_map.items():
        sym_str = str(sym) if not isinstance(sym, str) else sym
        sym_type = symbol_types.get(sym_str, "function")

        if w2v_mode == "nouns_fixed":
            if sym_type == "noun":
                # Fijar sustantivo con valor Word2Vec
                angle = word2vec_to_angle(sym_str, w2v_model)
                with torch.no_grad():
                    weight.data.fill_(angle)
                weight.requires_grad = False
                frozen_count += 1
            else:
                # Inicializar normalmente (near-identity)
                with torch.no_grad():
                    weight.data.uniform_(-init_scale, init_scale)

        elif w2v_mode == "all_init":
            # Inicializar TODOS desde Word2Vec, todos entrenables
            angle = word2vec_to_angle(sym_str, w2v_model, default_angle=0.0)
            with torch.no_grad():
                weight.data.fill_(angle)
            w2v_init_count += 1

        elif w2v_mode == "fanin_only":
            if sym_type == "fan":
                # Solo fan-in entrenable (near-identity init)
                with torch.no_grad():
                    weight.data.uniform_(-init_scale, init_scale)
            else:
                # Todo lo demas fijo desde Word2Vec
                angle = word2vec_to_angle(sym_str, w2v_model)
                with torch.no_grad():
                    weight.data.fill_(angle)
                weight.requires_grad = False
                frozen_count += 1

    trainable = sum(1 for w in model.weights if w.requires_grad)
    print(
        f"  W2V mode={w2v_mode}: {frozen_count} frozen, "
        f"{w2v_init_count} W2V-initialized, {trainable} trainable params"
    )


def get_symbol_metadata(
    model,
    symbol_types: dict[str, str],
    w2v_model,
) -> dict:
    """Devuelve metadatos de cada simbolo para guardar en resultados.

    Args:
        model: PennyLaneModel de lambeq.
        symbol_types: Dict ``symbol -> type``.
        w2v_model: Modelo Word2Vec de gensim.

    Returns:
        Dict ``symbol -> {type, value, trainable, has_w2v}``.
    """
    metadata: dict = {}
    for sym, weight in model.symbol_weight_map.items():
        sym_str = str(sym) if not isinstance(sym, str) else sym
        metadata[sym_str] = {
            "type": symbol_types.get(sym_str, "unknown"),
            "value": float(weight.item()),
            "trainable": bool(weight.requires_grad),
            "has_w2v": sym_str in w2v_model.wv,
        }
    return metadata


def compute_symbol_stats(
    symbol_types: dict[str, str],
    model,
) -> dict:
    """Calcula estadisticas agregadas de los simbolos del modelo.

    Args:
        symbol_types: Dict ``symbol -> type``.
        model: PennyLaneModel de lambeq.

    Returns:
        Dict con conteos: ``n_nouns``, ``n_verbs``, ``n_adjs``, ``n_fan``,
        ``n_function``, ``n_frozen``, ``n_trainable``, ``n_total``.
    """
    n_nouns = 0
    n_verbs = 0
    n_adjs = 0
    n_fan = 0
    n_function = 0
    n_frozen = 0
    n_trainable = 0

    for sym, weight in model.symbol_weight_map.items():
        sym_str = str(sym) if not isinstance(sym, str) else sym
        st = symbol_types.get(sym_str, "function")
        if st == "noun":
            n_nouns += 1
        elif st == "verb":
            n_verbs += 1
        elif st == "adj":
            n_adjs += 1
        elif st == "fan":
            n_fan += 1
        else:
            n_function += 1

        if weight.requires_grad:
            n_trainable += 1
        else:
            n_frozen += 1

    return {
        "n_nouns": n_nouns,
        "n_verbs": n_verbs,
        "n_adjs": n_adjs,
        "n_fan": n_fan,
        "n_function": n_function,
        "n_frozen": n_frozen,
        "n_trainable": n_trainable,
        "n_total": len(symbol_types),
    }
