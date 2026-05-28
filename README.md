# DisCoCirc — Clasificacion Cuantica de Sentimiento con Diagramas de Cuerdas

Clasificacion binaria de sentimiento sobre resenas de texto (IMDb, MC) usando **diagramas de cuerdas composicionales** (DisCoCirc) transformados en circuitos cuanticos variacionales mediante el **Sim4Ansatz** de lambeq.

[![Python 3.10](https://img.shields.io/badge/Python-3.10-blue.svg)](https://www.python.org/)
[![PennyLane](https://img.shields.io/badge/PennyLane-0.39+-green.svg)](https://pennylane.ai/)
[![lambeq](https://img.shields.io/badge/lambeq-0.4+-orange.svg)](https://cqcl.github.io/lambeq/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2-red.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## Tabla de Contenidos

- [Problema y Objetivo](#problema-y-objetivo)
- [Arquitectura](#arquitectura)
- [Pipeline de Datos](#pipeline-de-datos)
- [Word2Vec Angle Encoding](#word2vec-angle-encoding)
- [Estructura del Proyecto](#estructura-del-proyecto)
- [Instalacion](#instalacion)
- [Uso](#uso)
- [Resultados Esperados](#resultados-esperados)
- [Referencias](#referencias)

---

## Problema y Objetivo

**Problema**: Clasificacion binaria de sentimiento (positivo/negativo) sobre resenas textuales usando circuitos cuanticos generados a partir de la estructura gramatical del lenguaje (parseo CCG) mediante el formalismo DisCoCirc.

**Datasets**:

| Dataset | Muestras | Vocabulario | Origen |
|---------|----------|-------------|--------|
| **MC** (sintetico) | ~130 frases | 17 palabras | Reviews de comida/software |
| **IMDb** | 50K resenas | ~100K palabras | HuggingFace `datasets` |

**Objetivo**: Comparar el rendimiento de una arquitectura cuantica semanticamente informada (DisCoCirc + Sim4Ansatz) frente a arquitecturas tipo transformer (SASQuaTCh) para NLP, con foco en la escalabilidad del numero de qubits y la interpretabilidad linguistica del circuito.

---

## Arquitectura

El pipeline DisCoCirc transforma texto en circuitos cuanticos en 4 etapas:

```
Texto → Parseo CCG (depccg) → Diagrama DisCoCirc → Sim4Ansatz (lambeq) → PennyLaneModel
```

### Diagrama de flujo

```
┌──────────────┐     ┌──────────────────┐     ┌─────────────────┐     ┌──────────────────┐
│  Review      │────>│  Parseo CCG      │────>│  Diagrama        │────>│  Circuito         │
│  textual     │     │  (depccg)        │     │  DisCoCirc       │     │  PennyLane        │
└──────────────┘     └──────────────────┘     └─────────────────┘     └──────────────────┘
                            │                          │                       │
                            ▼                          ▼                       ▼
                     Arbol sintactico           Cajas + cables          Sim4Ansatz(θ)
                     con tipos CCG              (monoidal categories)   + 1-qubit fan-in
```

### Componentes

| Etapa | Herramienta | Descripcion |
|-------|-------------|-------------|
| **Parseo CCG** | `depccg` (Yoshikawa et al.) | Analisis sintactico Combinatory Categorial Grammar |
| **Diagrama DisCoCirc** | `discopy` + `lambeq` | Representacion como categorias monoidales: cajas = palabras, cables = tipos |
| **Sim4Ansatz** | `lambeq.Sim4Ansatz` | Transforma cada caja en un circuito de N qubits, con ansatz IQP + CNOTs |
| **Fan-in** | `lambeq` | Reduce N salidas a 1 qubit con CNOTs en cascada |
| **PennyLaneModel** | `lambeq.PennyLaneModel` | Circuito diferenciable entrenable con PyTorch |

### Parametros del circuito

- **Qubits por caja**: `ob_map_n` (noun) y `ob_map_t` (text/sentence). Default: 1 cada uno.
- **Capas Sim4Ansatz**: `n_layers`. Default: 1.
- **Qubits totales**: Variable por circuito, tipicamente 3-8 (MC) y 3-20 (IMDb).
- **Maximo de frases por review**: `max_sentences`. Default: 5.

---

## Pipeline de Datos

```
Review textual
    → Split en frases (max_sentences)
    → Parseo CCG de cada frase (depccg)
    → Construccion de diagrama DisCoCirc (lambeq)
    → Sim4Ansatz sobre cada caja + fan-in a 1 qubit
    → Circuito PennyLane
    → BCE Loss + CosineAnnealingWarmRestarts + AdamW
```

### Generacion offline

Los circuitos se pre-generan una vez y se guardan en disco (``C:\TFM\circuits_discocirc\``). El entrenamiento carga los circuitos pre-generados, evitando re-ejecutar el parseo CCG.

---

## Word2Vec Angle Encoding

DisCoCirc soporta 4 modos de inicializacion con embeddings semanticos:

| Modo | Flag | Descripcion | Parametros entrenables |
|------|------|-------------|----------------------|
| **Sin Word2Vec** | `--w2v-mode none` | Inicializacion aleatoria estandar | Todos los del Sim4Ansatz |
| **Nouns Fixed** | `--w2v-mode nouns_fixed` | Sustantivos inicializados con Word2Vec, resto aleatorio. Sustantivos **congelados** (no entrenables) | Solo verbos/adjetivos |
| **All Init** | `--w2v-mode all_init` | Todas las palabras inicializadas con Word2Vec (entrenables) | Todos |
| **Fan-in Only** | `--w2v-mode fanin_only` | Solo los parametros del fan-in son entrenables. Sustantivos con Word2Vec fijo. | Minimo (~10-20 params) |

### Como funciona

1. Se entrena un modelo Word2Vec CBOW sobre el corpus del dataset (train+dev+test).
2. Cada palabra en el diagrama DisCoCirc se asocia a su embedding de dimension `V` (``--v-word2vec``, default 8).
3. Los angulos de las rotaciones del Sim4Ansatz se inicializan con estos embeddings en lugar de valores aleatorios.
4. Segun el modo, algunos parametros se congelan (`requires_grad=False`).

**Ventaja de `fanin_only`**: Reduce drasticamente el numero de parametros entrenables, permitiendo escalar a mas muestras con menos riesgo de barren plateaus.

---

## Estructura del Proyecto

```
DisCoCirc/
├── README.md                     # Este archivo
├── TFM-environment.yml           # Entorno conda
├── TFM-explicit.txt              # Dependencias pip explicitas
├── .gitignore
│
├── config.py                     # Constantes, dataclass DisCoCircConfig, CLI
├── data_utils.py                 # Carga de datos (MC, IMDb), Word2Vec, tokenizacion
├── generate_circuits.py          # Pipeline de generacion: parseo CCG → diagramas → circuitos
├── train_model.py                # Pipeline de entrenamiento con PennyLaneModel
├── utils.py                      # Metricas, plotting, logging, guardado de resultados
├── main.py                       # Entry point CLI (--generate, --train)
├── w2v_encoding.py               # Identificacion de tipos de palabra y encoding Word2Vec
│
├── depccg_src/                   # Parser CCG (Yoshikawa et al., fuente local)
├── datasets/
│   ├── mc/                       # MC dataset (ficheros .txt)
│   └── imdb/                     # IMDb (gitignored)
├── images/
│   └── discocirc_exports/        # Diagramas y circuitos de ejemplo
├── circuits/                     # Circuitos pre-generados (obsoleto, ahora en C:\TFM\)
└── Prueba_DisCoCirc.ipynb        # Notebook exploratorio original
```

---

## Instalacion

### Opcion 1: Conda (recomendado)

```bash
cd DisCoCirc
conda env create -f TFM-environment.yml
conda activate TFM
```

### Opcion 2: pip

```bash
cd DisCoCirc
pip install -r TFM-explicit.txt
```

> **Nota**: El parser `depccg` esta incluido como fuente local en `depccg_src/`. Requiere compilacion Cython previa (`.pyd` incluido para Windows Python 3.10).

---

## Uso

### MC Dataset

```bash
conda activate TFM
cd DisCoCirc

# Generar circuitos + entrenar (sin Word2Vec) — ~30 min
python main.py --generate --train --dataset mc --epochs 200 --batch-size 10 --lr 0.001 --scheduler cosine

# Con Word2Vec sustantivos fijos
python main.py --generate --train --dataset mc --epochs 200 --w2v-mode nouns_fixed --v-word2vec 8

# Con Word2Vec todo inicializado
python main.py --generate --train --dataset mc --epochs 200 --w2v-mode all_init --v-word2vec 8

# Solo fan-in entrenable (minima cantidad de parametros)
python main.py --generate --train --dataset mc --epochs 200 --w2v-mode fanin_only --v-word2vec 8
```

### IMDb Dataset

```bash
# Subset equitativo (~1200 train, ~6h)
python main.py --generate --train --dataset imdb --n-train 1200 --n-test 300 --max-qubits 12 --epochs 200 --w2v-mode nouns_fixed --v-word2vec 8

# Con fan-in only (menos parametros, potencialmente mas muestras)
python main.py --generate --train --dataset imdb --n-train 1500 --n-test 500 --max-qubits 12 --epochs 200 --w2v-mode fanin_only --v-word2vec 8
```

### Solo generar circuitos (sin entrenar)

```bash
python main.py --generate --dataset mc
```

### Solo entrenar (con circuitos ya generados)

```bash
python main.py --train --dataset mc
```

---

## Resultados Esperados

| Dataset | Modo | Muestras train | Qubits (media) | Parametros | Test Acc esperada | Tiempo estimado |
|---------|------|---------------|----------------|------------|-------------------|-----------------|
| MC | none | ~130 | 3-8 | ~50-200 | 75-85% | ~30 min |
| MC | nouns_fixed | ~130 | 3-8 | ~30-100 | 75-85% | ~30 min |
| MC | fanin_only | ~130 | 3-8 | ~10-20 | 70-80% | ~15 min |
| IMDb (eq) | nouns_fixed | ~1200 | 3-20 (prom 8-12) | ~100-500 | 55-65% | ~5-7h |
| IMDb (full) | — | — | — | — | NO factible | — |

> **Nota**: DisCoCirc es computacionalmente mas costoso que SASQuaTCh porque los circuitos varian en numero de qubits y cada circuito requiere compilacion JIT individual en PennyLane. El modo `fanin_only` reduce el numero de parametros entrenables y puede acelerar el entrenamiento significativamente.

---

## Referencias

1. **DisCoCirc** (2021): "A Quantum Model for Compositional Natural Language" — [arXiv:2108.09904](https://arxiv.org/abs/2108.09904)
2. **DisCoCat** (2010): "Mathematical Foundations for a Compositional Distributional Model of Meaning" — Coecke et al., arXiv:1003.4394
3. **lambeq** (2021): "lambeq: An Efficient High-Level Python Library for Quantum NLP" — [arXiv:2110.04236](https://arxiv.org/abs/2110.04236)
4. **depccg** (2019): "CCG Supertagging with an RNN" — Yoshikawa et al.
5. **Sim4Ansatz**: [lambeq documentation](https://cqcl.github.io/lambeq/)
6. **SASQuaTCh** (2024): "Learning with SASQuaTCh: a Novel Variational Quantum Transformer" — [arXiv:2403.14753](https://arxiv.org/abs/2403.14753) (modelo de comparacion)
7. **PennyLane**: [pennylane.ai](https://pennylane.ai/)

---
