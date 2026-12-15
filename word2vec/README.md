# Clasificación temática de proyectos CORDIS mediante Word2Vec

## 1. Objetivo y metodología

Se estudia la capacidad de Word2Vec para representar los resúmenes de proyectos europeos y clasificarlos según EuroSciVoc. Se comparan un baseline mayoritario, regresión logística (LR) y una red neuronal propia (MLP) implementada en PyTorch. El problema principal comprende 39 categorías de segundo nivel (L2); adicionalmente se estudian las seis ramas de primer nivel (L1).

| Partición | Proyectos | Uso |
|---|---:|---|
| Entrenamiento (70 %) | 22.387 | Ajuste de representaciones y clasificadores |
| Validación (15 %) | 4.797 | Selección de hiperparámetros y épocas |
| Test (15 %) | 4.798 | Evaluación final |

Se utiliza Macro-F1 como criterio principal, por el fuerte desequilibrio entre clases, y Accuracy como métrica complementaria. Macro-F1 es la media no ponderada del F1 de las clases, donde $F1=2PR/(P+R)$; Accuracy es la proporción de predicciones correctas. El baseline predice siempre la clase más frecuente del entrenamiento. El test no interviene en la selección de configuraciones.

## 2. Representación Word2Vec

Se aplica `gensim.utils.simple_preprocess` a los resúmenes: minúsculas, tokenización y filtrado por longitud, sin eliminar stopwords ni lematizar. Se entrena Word2Vec exclusivamente con el corpus de entrenamiento, mediante Skip-gram, que aprende a predecir palabras del contexto a partir de una palabra central. Se elige un modelo propio para adaptar el vocabulario al dominio científico del corpus; no se realiza una comparación experimental con embeddings preentrenados externos.

| Hiperparámetro | Valor |
|---|---|
| Dimensión | 200 |
| Ventana | 5 |
| Frecuencia mínima | 5 |
| Arquitectura | Skip-gram (`sg=1`) |
| Épocas | 10 |
| Workers | 4 |
| Semilla | 42 |

El vocabulario resultante contiene **28.471 palabras**. Cada resumen se representa mediante la media de los embeddings de sus tokens reconocidos:

$$x_d=\frac{1}{|I_d|}\sum_{i\in I_d}v(w_i)$$

Aquí $I_d$ contiene las posiciones de los tokens presentes en el vocabulario. Los términos OOV se ignoran; si no hay ninguno reconocido, se asigna un vector nulo antes del escalado.

| Partición | Cobertura de tokens | Documentos sin tokens reconocidos |
|---|---:|---:|
| Entrenamiento | 98,37 % | 0 |
| Validación | 97,71 % | 0 |
| Test | 97,72 % | 1 |

Se ajusta `StandardScaler` únicamente en entrenamiento y se aplica la misma transformación a las otras particiones. Las matrices finales tienen dimensiones 22.387 × 200, 4.797 × 200 y 4.798 × 200. La cobertura elevada no garantiza separabilidad temática: el promedio pierde el orden de las palabras y diluye información específica del contexto.

## 3. Regresión logística

Se emplea `LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)`. La ponderación compensa el desequilibrio y la regularización se selecciona mediante Macro-F1 de validación.

| C | Macro-F1 | Accuracy |
|---:|---:|---:|
| 0,001 | 0,2796 | 0,3575 |
| **0,01** | **0,2868** | **0,3763** |
| 0,1 | 0,2767 | 0,3744 |
| 1 | 0,2605 | 0,3629 |
| 10 | 0,2575 | 0,3609 |

Se selecciona C=0,01, con una mejora relativa del Macro-F1 de aproximadamente 10,1 % respecto a C=1. El baseline de validación obtiene 0,0050 de Macro-F1 y 10,82 % de Accuracy. La representación contiene información discriminativa, aunque las clases minoritarias siguen siendo difíciles de reconocer.

## 4. Red neuronal MLP y optimización

La MLP inicial recibe 200 características, tiene dos capas ocultas de 128 y 64 neuronas con ReLU y Dropout 0,2, y 39 logits de salida. Las etiquetas se codifican con `LabelEncoder` ajustado en entrenamiento. Se utiliza Adam y `CrossEntropyLoss`, que incorpora internamente LogSoftmax; la predicción se obtiene por argmax de los logits.

Para tratar el desequilibrio se estudia la ponderación $w_k=(N/(K N_k))^\alpha$, con N documentos, K clases y N_k ejemplos de la clase k. Los casos α=0, 0,5 y 1 corresponden a ponderación uniforme, suavizada y balanceada. La pérdida de cada lote es la suma de las entropías cruzadas ponderadas dividida entre la suma de los pesos de sus ejemplos. En L2, biological sciences cuenta con 2.425 ejemplos de entrenamiento y other medical sciences con 6: la relación de pesos balanceados es 404,17, reducida a 20,10 con la raíz cuadrada.

La MLP inicial (36.519 parámetros) alcanza su mejor Macro-F1 de validación en la época 25 (0,286259; Accuracy 37,23 %). La pérdida de validación alcanza su mínimo en la época 5 (2,4582) y aumenta después, mientras disminuye la de entrenamiento, señal de sobreajuste. Se selecciona por Macro-F1 y no por pérdida: una predicción errónea más confiada puede incrementar la entropía cruzada sin alterar la clase predicha.

### 4.1. Búsqueda secuencial de hiperparámetros

Cada etapa conserva la mejor configuración anterior y modifica un hiperparámetro. Se mantienen los embeddings y las particiones; no es una búsqueda exhaustiva ni permite atribuir efectos independientes a cada parámetro.

| Etapa | Candidatos (Macro-F1 de validación) | Selección |
|---|---|---|
| Dropout | 0: 0,2906; 0,2: 0,2863; 0,4: 0,2681; 0,5: 0,2465 | 0 |
| Weight decay | 0: 0,2906; 0,0001: 0,2843; 0,001: 0,2880 | 0 |
| Ponderación | Uniforme: 0,2907; suavizada: 0,3133; balanceada: 0,2906 | Suavizada |
| Capas ocultas | 64→32: 0,3129; 128→64: 0,3133; 256→128: 0,3221 | 256→128 |
| Learning rate | 0,0005: 0,3330; 0,001: 0,3221; 0,002: 0,3091 | 0,0005 |
| Batch size | 64: 0,3243; 128: 0,3330; 256: 0,3339 | 256 |

La ponderación suavizada aporta el mayor incremento en esta secuencia (+2,266 puntos porcentuales, pp). El batch de 256 obtiene el mejor Macro-F1 y reduce el tiempo de entrenamiento de 31,77 a 20,91 s respecto al batch de 128 en el entorno original. No se observa beneficio de Dropout ni weight decay entre las alternativas probadas.

| Configuración | Inicial | Optimizada |
|---|---|---|
| Arquitectura | 200→128→64→39 | 200→256→128→39 |
| Parámetros | 36.519 | 89.383 |
| Activación | ReLU | ReLU |
| Dropout / weight decay | 0,2 / 0 | 0 / 0 |
| Ponderación | Balanceada | Suavizada |
| Optimizador | Adam | Adam |
| Learning rate | 0,001 | 0,0005 |
| Batch | 128 | 256 |
| Épocas máximas | 30 | 30 |
| Mejor época | 25 | 21 |
| Macro-F1 validación | 0,286259 | 0,333939 |
| Accuracy validación | 37,23 % | 45,01 % |

[Resultados detallados de optimización](results/resumen_optimizacion_MLP.csv) · [Configuración final](results/config_mlp_optimizada.json)

### 4.2. Estabilidad frente a la semilla

Con Word2Vec fijo se repite el entrenamiento de la MLP optimizada con tres semillas.

| Semilla | Mejor época | Macro-F1 | Accuracy |
|---:|---:|---:|---:|
| 42 | 21 | 0,333939 | 0,450073 |
| 123 | 14 | 0,319084 | 0,444653 |
| 2026 | 18 | 0,319897 | 0,440901 |
| Media | — | 0,324307 | 0,445209 |
| Desviación típica muestral | — | 0,008352 | 0,004611 |

Las tres ejecuciones superan la LR optimizada en validación. Se conserva la semilla 42, utilizada durante la optimización, antes de evaluar test. Tres ejecuciones permiten un análisis descriptivo, no una inferencia robusta sobre la variabilidad del entrenamiento completo.

## 5. Evaluación final L2

| Modelo | Macro-F1 validación | Macro-F1 test | Accuracy test | Aciertos | Errores |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,0050 | 0,005014 | 10,84 % | 520 | 4.278 |
| LR optimizada | 0,286842 | 0,295269 | 39,10 % | 1.876 | 2.922 |
| **MLP optimizada** | **0,333939** | **0,328417** | **44,75 %** | **2.147** | **2.651** |

![Comparación Macro-F1 en test](figures/comparacion_test_Word2Vec_macro_f1.png)

La MLP mejora 3,31 pp en Macro-F1 y 5,65 pp en Accuracy frente a LR, con 271 aciertos netos adicionales y una reducción relativa del error del 9,27 %. La caída de Macro-F1 de validación a test es de 0,55 pp para la MLP, mientras LR mejora 0,84 pp. No se reajustan los modelos con estos resultados.

### 5.1. Incertidumbre estadística

Se realiza bootstrap pareado con 2.000 remuestreos de 4.798 documentos con reemplazo (semilla 42). En cada réplica se utilizan los mismos índices para ambos clasificadores y se calcula Macro-F1 con las 39 clases fijas y `zero_division=0`. Los IC del 95 % se estiman mediante los percentiles 2,5 y 97,5.

| Modelo | IC 95 % Macro-F1 | IC 95 % Accuracy |
|---|---|---|
| Baseline | [0,004655; 0,005377] | [0,099833; 0,117132] |
| LR | [0,279831; 0,308374] | [0,377241; 0,404544] |
| MLP | [0,303618; 0,347693] | [0,432680; 0,461031] |

| Diferencia MLP − LR | Observada (pp) | Error estándar (pp) | IC 95 % (pp) |
|---|---:|---:|---|
| Macro-F1 | +3,31 | 0,94 | [+1,36; +4,96] |
| Accuracy | +5,65 | 0,56 | [+4,56; +6,67] |

![Comparación bootstrap pareada](figures/bootstrap_comparacion_pareada.png)

Ambos intervalos de las diferencias excluyen cero, lo que respalda la mejora de la MLP. El solapamiento de los intervalos individuales de Macro-F1 no invalida el contraste pareado. El análisis es condicional a los modelos entrenados y supone documentos aproximadamente independientes; no incorpora la variabilidad del entrenamiento ni resuelve la escasez de muestras de algunas clases.

### 5.2. Rendimiento por categoría

La MLP mejora el F1 en 27 de las 39 categorías, empeora en 10 y mantiene 2. La mediana pasa de 0,2857 a 0,3617. Algunos resultados representativos son:

| Categoría | Test | F1 LR | F1 MLP |
|---|---:|---:|---:|
| Physical sciences | 392 | 0,5148 | 0,5641 |
| Biological sciences | 520 | 0,4845 | 0,5493 |
| Mathematics | 140 | 0,5436 | 0,5305 |
| Clinical medicine | 283 | 0,4471 | 0,5247 |
| Environmental engineering | 304 | 0,4699 | 0,5091 |
| Environmental biotechnology | 4 | 0,0465 | 0,3333 |
| Other humanities | 9 | 0,1224 | 0,0000 |
| Other medical sciences | 1 | 0,0000 | 0,0000 |
| Veterinary sciences | 3 | 0,0000 | 0,0000 |

![F1 por categoría](figures/comparacion_f1_por_categoria.png)

La correlación de Spearman entre frecuencia de entrenamiento y F1 es 0,891476 para LR y 0,868597 para MLP (p < 0,000001 en ambos casos). Para la frecuencia frente a la mejora de F1 se obtiene ρ=0,042006 (p=0,799569): no se detecta una relación monótona. Estos resultados son exploratorios y no prueban causalidad ni independencia. Las mejoras de clases con muy pocos ejemplos deben interpretarse con cautela.

![Frecuencia y rendimiento](figures/frecuencia_rendimiento_Word2Vec.png)

[Resultados de las 39 categorías](results/metricas_por_categoria_Word2Vec.csv) · [Correlaciones](results/correlacion_frecuencia_rendimiento.csv)

## 6. Análisis jerárquico y clasificación L1

Se reconstruye la correspondencia L2→L1 mediante los códigos EuroSciVoc. La memoria original documenta la comprobación de las 39 correspondencias con `full_code` y `full_path` de `SciVocCodes.xlsx`. La tabla resultante se conserva en [jerarquia_EuroSciVoc.csv](results/jerarquia_EuroSciVoc.csv).

| Rama L1 | Categorías L2 |
|---|---:|
| Medical and health sciences | 5 |
| Natural sciences | 6 |
| Engineering and technology | 11 |
| Agricultural sciences | 4 |
| Social sciences | 8 |
| Humanities | 5 |

Se construyen matrices de confusión absolutas y normalizadas por filas, ordenadas por ramas. La diagonal representa aciertos exactos, los bloques diagonales fuera de la diagonal representan errores entre hermanas y los bloques restantes representan errores entre ramas. Se usan escalas comunes para comparar clasificadores.

![Matriz normalizada MLP](figures/matriz_confusion_MLP_normalizada.png)

| Tipo de predicción | LR | MLP |
|---|---:|---:|
| Aciertos exactos | 1.876 | 2.147 |
| Errores entre hermanas | 1.027 | 943 |
| Errores entre ramas | 1.895 | 1.708 |
| Total errores | 2.922 | 2.651 |
| Accuracy L1 agrupada | 60,50 % | 64,40 % |

![Errores jerárquicos](figures/comparacion_errores_jerarquicos.png)

La MLP reduce ambos tipos de error (8,18 % y 9,87 %, respectivamente). La proporción de errores entre hermanas permanece similar (35,15 % frente a 35,57 %). Destacan biological sciences → basic medicine (50), computer and information sciences → electrical engineering, electronic engineering, information engineering (45) y clinical medicine → basic medicine (39). La proximidad temática y la multidisciplinariedad son explicaciones plausibles, no verificadas individualmente.

### 6.1. Clasificación directa frente a agrupación

Se entrena otra MLP con arquitectura 200→256→128→6, los mismos hiperparámetros y pesos suavizados recalculados para L1. Se selecciona la época 11 (Macro-F1 de validación 0,602521; Accuracy 64,60 %). Se compara con la agrupación de la clase L2 predicha mediante argmax, no con la suma de probabilidades por rama.

| Modelo | Macro-F1 test | Accuracy test | Aciertos |
|---|---:|---:|---:|
| Baseline L1 | 0,093840 | 0,391830 | 1.880 |
| MLP L2 agrupada | 0,604065 | 0,644018 | 3.090 |
| MLP L1 directa | 0,603341 | 0,648187 | 3.110 |

![Comparación L1](figures/comparacion_final_L1.png)

Bootstrap pareado (2.000 réplicas), diferencia directa − agrupada:

| Métrica | Diferencia (pp) | IC 95 % (pp) |
|---|---:|---|
| Macro-F1 | −0,0724 | [−1,3882; +1,3839] |
| Accuracy | +0,4168 | [−0,6253; +1,5423] |

Los intervalos contienen cero: no hay evidencia suficiente de superioridad de una estrategia, lo cual no demuestra equivalencia. La agrupación permite ofrecer dos granularidades con un único clasificador L2. Las métricas L1 y L2 corresponden a problemas distintos y no deben interpretarse como una mejora del mismo problema de clasificación.

## 7. Migración a GitHub y reproducibilidad

El desarrollo experimental se realizó en Google Colab. Para independizar la ejecución del notebook y de Google Drive, se exportaron los modelos originales, escalador, codificadores, resultados y figuras y se implementaron tres scripts Python ejecutables desde terminal. Se verificaron en Windows con Python 3.11 y un entorno virtual. Los modelos originales se conservan sin cambios.

```text
CORDIS-Classification/
├── data/                       # Particiones locales, no publicadas
└── word2vec/
    ├── README.md
    ├── requirements.txt
    ├── predict.py
    ├── evaluate.py
    ├── train.py
    ├── models/                 # Modelos originales de Colab
    ├── models_retrained/       # Generado localmente, ignorado por Git
    ├── results/                # CSV y JSON de experimentos
    ├── figures/                # Figuras PNG y SVG
    └── notebooks/Word2Vec.ipynb
```

### 7.1. Instalación y datos

Desde la raíz del repositorio, en Windows CMD:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r word2vec\requirements.txt
```

El entorno local comprobado utiliza NumPy 2.2.6, SciPy 1.15.3, Gensim 4.4.0, pandas 2.2.3, scikit-learn 1.6.1 y PyTorch 2.6.0 (CPU). Las versiones compatibles se recogen en `requirements.txt`; no se presentan como una reconstrucción exacta del entorno original de Colab. Si se desea instalar explícitamente PyTorch CPU: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.

Para evaluar y entrenar, colocar las particiones originales `train.csv`, `validation.csv` y `test.csv` en `data/`. Los scripts requieren las columnas `summary` y `label_l2`; la correspondencia L1 se carga desde `results/jerarquia_EuroSciVoc.csv`. Los CSV de datos, el entorno virtual y los modelos regenerados se excluyen mediante `.gitignore`. La generación de las particiones a partir del dataset bruto depende del preprocesamiento común del grupo y no está implementada en estos tres scripts.

### 7.2. `predict.py`: inferencia individual

Carga Word2Vec y el escalador, tokeniza el resumen, calcula el vector medio y aplica el clasificador seleccionado. Devuelve la categoría y la cobertura del vocabulario. Si no reconoce ningún token, rechaza la entrada individual en lugar de emitir una predicción sin información léxica.

```cmd
python word2vec\predict.py --model mlp-l2 --text "Development of satellite communication systems and advanced radio frequency antennas."
```

Los modos disponibles son `lr` (LR L2), `mlp-l2` (MLP L2), `mlp-l1` (MLP directa L1) y `mlp-grouped` (MLP L2 agrupada a L1). Por defecto utiliza `models/`; añadir `--retrained` selecciona `models_retrained/`. La predicción individual no requiere los CSV del dataset.

### 7.3. `evaluate.py`: evaluación reproducible

Carga los modelos una sola vez, reconstruye las características desde los resúmenes de test y calcula Macro-F1, Accuracy, aciertos y errores. Conserva el vector nulo previo al escalado para documentos totalmente OOV, de acuerdo con la evaluación original. Si está disponible `train.csv`, calcula también ambos baselines mayoritarios; en caso contrario los omite.

```cmd
python word2vec\evaluate.py
python word2vec\evaluate.py --retrained
```

Admite `--test` y `--train` para indicar rutas alternativas. Guarda los resultados en `results/evaluacion_local.csv` o `results/evaluacion_retrained.csv`, respectivamente, sin sobrescribir las tablas experimentales originales.

### 7.4. `train.py`: entrenamiento desde cero

Entrena Word2Vec exclusivamente con entrenamiento, genera los vectores, ajusta el escalador y entrena LR y ambas MLP con las configuraciones finales. Selecciona los pesos neuronales por Macro-F1 de validación durante 30 épocas y guarda modelos, codificadores e historiales en `models_retrained/`. No utiliza test ni repite la búsqueda de hiperparámetros, que queda documentada en el notebook experimental.

```cmd
python word2vec\train.py
python word2vec\evaluate.py --retrained
```

Admite `--train`, `--validation` y `--workers`. La semilla es 42; el entrenamiento multihilo de Word2Vec y las diferencias de entorno impiden garantizar identidad numérica entre ejecuciones. Una nueva ejecución reemplaza los artefactos de `models_retrained/`, no los originales.

### 7.5. Verificación experimental en Windows

La evaluación de los modelos originales reconstruyó una matriz de 4.798 × 200 y reprodujo las seis métricas originales a la precisión registrada. Posteriormente se entrenaron todos los modelos desde cero, obteniendo nuevamente un vocabulario de 28.471 palabras.

| Modelo | Macro-F1 validación original | Macro-F1 validación reentrenado |
|---|---:|---:|
| LR L2 | 0,286842 | 0,298439 |
| MLP L2 | 0,333939 | 0,325223 |
| MLP L1 | 0,602521 | 0,603626 |

La mejor época de la MLP L2 fue nuevamente la 21; para L1 fue la 8 frente a la 11 original.

| Modelo | Macro-F1 original | Macro-F1 reentrenado | Accuracy original | Accuracy reentrenada |
|---|---:|---:|---:|---:|
| Baseline L2 | 0,005014 | 0,005014 | 0,108378 | 0,108378 |
| LR L2 | 0,295269 | 0,290339 | 0,390996 | 0,386203 |
| MLP L2 | 0,328417 | 0,322568 | 0,447478 | 0,453314 |
| MLP L2 agrupada | 0,604065 | 0,605131 | 0,644018 | 0,649437 |
| MLP L1 directa | 0,603341 | 0,611691 | 0,648187 | 0,651521 |
| Baseline L1 | 0,093840 | 0,093840 | 0,391830 | 0,391830 |

Las diferencias en test son inferiores a 1 pp en ambas métricas. Se mantiene la ventaja de la MLP sobre LR en L2. También se verificaron los cuatro modos de inferencia original y la inferencia MLP L2 reentrenada. Estos resultados respaldan la portabilidad y reproducibilidad metodológica, sin demostrar equivalencia estadística. Los resultados oficiales siguen siendo los originales, no se selecciona el modelo en función del test reentrenado.

[Evaluación original local](results/evaluacion_local.csv) · [Evaluación reentrenada](results/evaluacion_retrained.csv)

## 8. Conclusiones y limitaciones

Word2Vec proporciona representaciones compactas de 200 dimensiones y elevada cobertura léxica. La MLP optimizada mejora significativamente a LR según el bootstrap pareado en L2, aunque persisten dificultades en clases minoritarias y disciplinas semánticamente próximas. En L1 no se detecta una diferencia estadísticamente apreciable entre entrenamiento directo y agrupación. La migración permite reutilizar y reentrenar los modelos fuera de Colab.

El promedio de embeddings no conserva el orden ni el contexto específico, la búsqueda secuencial no garantiza un óptimo global y la incertidumbre estimada no incluye toda la variabilidad del entrenamiento. La comparación con TF-IDF y Transformers, y la generación reproducible de las particiones desde el dataset bruto, corresponden a la integración común del proyecto.

**Material complementario:** [notebook experimental](notebooks/Word2Vec.ipynb), [resultados numéricos](results/) y [figuras](figures/).

## 9. Extensión: clasificación jerárquica

Como ampliación del proyecto básico, se ha desarrollado un clasificador jerárquico basado en una MLP L1 y seis redes neuronales especializadas en las correspondientes subcategorías L2 de EuroSciVoc.

Se compara esta arquitectura con la clasificación plana, incluyendo un experimento con oráculo, bootstrap pareado y análisis de propagación de errores.

La clasificación jerárquica obtiene un Macro-F1 del 29,73 %, frente al 32,84 % del modelo plano. El experimento con oráculo alcanza el 49,74 %, identificándose la predicción de la raíz como el principal cuello de botella.

[Consultar la memoria completa de la extensión jerárquica](extension_jerarquica/README.md).