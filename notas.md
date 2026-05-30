# TODO

- DONE Probar con dataset MC

- DONE Dejarlo de noche corriendo con más reviews, unas 2k

- DONE Qué pasa en el test con los parámetros de las palabras que no aparecieron en el train? Se dejan a 0, o ángulo al azar? --------- Se ponen al azar al hacer `model.initialise_weights()`:

```python
def initialise_weights(self) -> None:
        """Initialise the weights of the model.

        Raises
        ------
        ValueError
            If `model.symbols` are not initialised.

        """
        self._reinitialise_modules()
        if not self.symbols:
            raise ValueError('Symbols not initialised. Instantiate through '
                             '`PennyLaneModel.from_diagrams()`.')
        self.weights = torch.nn.ParameterList(
            [torch.nn.Parameter(torch.rand(1).squeeze())
             for _ in self.symbols]
        )

        self.symbol_weight_map = dict(zip(self.symbols, self.weights))

```

# Notas

## Generación de circuitos

- El parseo de algunos texos falla porque con `min_noun_freq=2`, no hay suficientes sustantivos repetidos para hacer un circuito. Se solucionaría del todo bajando a `min_noun_freq=1`, o parcialmente tomando más frases. En ocasiones falla porque el parser no conoce ningún sustantivo de los que aparecen, pero más raro (para pocas frases)

- Ojo, bastantes fallos son provocados al poner un número máximo de cúbits bajo, ya que hay reviews cuya primera frase ya tiene más cúbits que ese máximo.

- La conversión a circuito falla otras veces al componer frases, cuando depccg genera parsers difíciles que _tree2sandwiches_rec no consigue manejar.

- `min_noun_freq` actúa dentro de cada review, no a nivel global. Busca repeticiones de sustantivos dentro de cada review, no entre reviews.

- Parece que es mejor mantener los circuitos simples, aunque tengan menos expresividad, para evitar sobreajuste y que generalice mejor. (Mantener una ratio parámetros/trainingsamples baja)

- Subir `min_noun_freq` simplifica mucho los circuitos, pero aumenta aún más OOV.

## Entrenamiento

- Para que pueda haber entrenamiento útil, si una palabra aparece en varias reviews, se codifica con los mismos parámetros. Los parámetros de palabras que solo aparecen en una review se entrenan con esa review, pero no aportan nada al modelo.

- Uso de GPU en entrenamiento:

    - `train_model` debo ejecutarlo en el wsl si quisiera poder usar gpu con pennylane. El wsl2 ya lo tengo configurado con ubunto, miniconda y mi entorno. El comando para el cmd sería `wsl -d Ubuntu-22.04 -- bash -c "source ~/miniconda3/etc/profile.d/conda.sh; conda activate TFM; cd '/mnt/c/Users/alareo/OneDrive/Física/Máster/TFM/Código'; python train_model.py"`

    - Acelerar con gpu solo compensa para número de cúbits tirando a alto (más frases y/o más sustantivos), por overhead. Aunque hay un compromiso de memoria, mi GPU tiene 8GB de VRAM, y mi CPU 32GB de RAM. Y compensa en la ejecución de circuitos, pero ni siquiera en el entrenamiento, ya que por construcción autograd no puede hacer backprop con gpu ([link](https://discuss.pennylane.ai/t/backprop-for-lightning-gpu/3835)), y tampoco adjoint porque lambeq usa qml.probs() y no qml.expval(), solo queda parameter-shift, que es el más lento. Sucede lo mismo con el backend lightning.qubit por el mismo motivo, hay que usar default.qubit.

# Resultados

## IMDb

### Máximo circuitos de 12 cúbits, min_noun_freq=1

#### 25 reviews de train

Test accuracy: 0.5000

Tiempo total: 0:10:21

#### 373 reviews de train

Test accuracy: 0.5773

Tiempo total: 2:05:40

![373 reviews de train](../../../../../../../../TFM/results_discocirc/2053_290326_1905_290326_r400_f5_mnf1_nmax12_e30_lr001/training_curves.png)

#### 1453 reviews de train

Test accuracy: 0.5219

Tiempo total: 6:30:00

![1453 reviews de train](../../../../../../../../TFM/results_discocirc/2206_010426_1424_010426_r2000_f5_mnf1_nmax10_e80_lr0001/training_curves.png)
## MC discocirc

### Run 1: N_LAYERS = 2, OB_MAP_N = 2, EPOCHS = 30, LR = 0.01, BATCH_SIZE = 10

Test accuracy: 0.6000

Tiempo total:  0:59:18 

![MC discocirc 1](../../../../../../../../TFM/results_discocirc/2052_300326_mcd_2044_300326_r240_f6_mnf1_e30_lr001/training_curves.png)

### Run 2: N_LAYERS = 1, OB_MAP_N = 1, EPOCHS = 100, LR = 0.001, BATCH_SIZE = 5

Test accuracy: 0.6500

Tiempo total:  0:32:36 

![MC discocirc 2](../../../../../../../../TFM/results_discocirc/2241_300326_mcd_2216_300326_r240_f6_mnf1_e100_lr0001/training_curves.png)

Podría mejorarse escogiendo mejor hiperparámetros, optimizador y métodos de regularización.

### Run 3: N_LAYERS = 2, OB_MAP_N = 2 y regularización

Test accuracy: 0.5500

Tiempo total:  2:23:45

![MC discocirc 3](../../../../../../../../TFM/results_discocirc/1102_020426_mcd_2044_300326_r240_f6_mnf1_e80_lr0001/training_curves.png)