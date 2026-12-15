# CORDIS — Clasificación temática de proyectos de investigación

**Procesamiento de Datos · Máster en Ingeniería de Telecomunicación · Universidad Carlos III de Madrid**

Informe del proyecto final. Se estudia la clasificación multiclase de resúmenes de proyectos de investigación financiados por la Unión Europea (Horizonte 2020) mediante diferentes representaciones textuales y modelos de aprendizaje automático.

> **Estado del informe:** borrador de integración. Los apartados de Word2Vec y la extensión jerárquica están desarrollados; los apartados comunes y las demás representaciones deben ser completados y verificados por el equipo. Las tablas de comparación aún no constituyen una evaluación global.

## Índice

1. [Planteamiento del problema](#1-planteamiento-del-problema)
2. [Conjunto de datos y análisis exploratorio](#2-conjunto-de-datos-y-análisis-exploratorio)
3. [Protocolo experimental común](#3-protocolo-experimental-común)
4. [Representación TF-IDF](#4-representación-tf-idf)
5. [Representación Word2Vec](#5-representación-word2vec)
6. [Embeddings contextuales](#6-embeddings-contextuales)
7. [Fine-tuning de un Transformer](#7-fine-tuning-de-un-transformer)
8. [Comparación global y discusión](#8-comparación-global-y-discusión)
9. [Extensión: clasificación jerárquica EuroSciVoc](#9-extensión-clasificación-jerárquica-euroscivoc)
10. [Conclusiones y limitaciones globales](#10-conclusiones-y-limitaciones-globales)
11. [Reproducibilidad y contribuciones](#11-reproducibilidad-y-contribuciones)

## 1. Planteamiento del problema

El objetivo es predecir la categoría temática EuroSciVoc de un proyecto a partir de su resumen (`summary`). El problema principal se formula a nivel L2, con 39 categorías en el conjunto utilizado por Word2Vec; se estudia también la clasificación L1 en seis ramas. Se compararán TF-IDF, Word2Vec y embeddings contextuales con clasificadores supervisados, así como un Transformer adaptado mediante fine-tuning. El estudio adicional analiza si la estructura jerárquica mejora la clasificación L2.

## 2. Conjunto de datos y análisis exploratorio

El fichero original `projects.xlsx` contiene 35.378 registros de proyectos H2020, según el enunciado. La taxonomía se proporciona en `SciVocCodes.xlsx`. Los datos proceden de [CORDIS, portal de datos de la Unión Europea](https://data.europa.eu/data/datasets/cordish2020projects).

> **Pendiente — análisis de datos y partición:** describir el filtrado, la selección de etiquetas, la distribución y el desequilibrio de clases, los tamaños finales, las figuras exploratorias y el procedimiento exacto para regenerar las particiones. Añadir rutas relativas al código y a las figuras correspondientes.

## 3. Protocolo experimental común

La evaluación debe distinguir entrenamiento, validación y test. Se utiliza Macro-F1 como métrica principal por el desequilibrio de clases y Accuracy como métrica complementaria. Los hiperparámetros se seleccionan sin utilizar test. Las comparaciones entre representaciones deben realizarse sobre las mismas observaciones.

En Word2Vec se utilizaron 22.387 proyectos de entrenamiento, 4.797 de validación y 4.798 de test. La coincidencia exacta de las particiones de las distintas representaciones (identificadores, etiquetas y orden cuando corresponda) queda pendiente de verificación por el grupo.

> **Pendiente — protocolo común:** documentar semilla, procedimiento de partición, estratificación, comprobación de coincidencia de proyectos y configuración de la evaluación comparativa.

## 4. Representación TF-IDF

> **Pendiente — responsable de TF-IDF:** incorporar preprocesamiento, configuración de la representación, modelos, selección de hiperparámetros, resultados de validación y test, F1 por clase, matrices de confusión, incertidumbre, análisis L1 y reproducibilidad. Incluir tablas y figuras en este informe.

## 5. Representación Word2Vec

Documentación específica: [README de Word2Vec](word2vec/README.md).

### 5.1. Objetivo y metodología

Se estudia la capacidad de Word2Vec para representar los resúmenes de proyectos europeos y clasificarlos según EuroSciVoc. Se comparan un baseline mayoritario, regresión logística (LR) y una red neuronal propia (MLP) implementada en PyTorch. El problema principal comprende 39 categorías de segundo nivel (L2); adicionalmente se estudian las seis ramas de primer nivel (L1).

| Partición | Proyectos | Uso |
|---|---:|---|
| Entrenamiento (70 %) | 22.387 | Ajuste de representaciones y clasificadores |
| Validación (15 %) | 4.797 | Selección de hiperparámetros y épocas |
| Test (15 %) | 4.798 | Evaluación final |

Se utiliza Macro-F1 como criterio principal, por el fuerte desequilibrio entre clases, y Accuracy como métrica complementaria. Macro-F1 es la media no ponderada del F1 de las clases, donde $F1=2PR/(P+R)$; Accuracy es la proporción de predicciones correctas. El baseline predice siempre la clase más frecuente del entrenamiento. El test no interviene en la selección de configuraciones.

### 5.2. Representación Word2Vec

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

### 5.3. Regresión logística

Se emplea `LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)`. La ponderación compensa el desequilibrio y la regularización se selecciona mediante Macro-F1 de validación.

| C | Macro-F1 | Accuracy |
|---:|---:|---:|
| 0,001 | 0,2796 | 0,3575 |
| **0,01** | **0,2868** | **0,3763** |
| 0,1 | 0,2767 | 0,3744 |
| 1 | 0,2605 | 0,3629 |
| 10 | 0,2575 | 0,3609 |

Se selecciona C=0,01, con una mejora relativa del Macro-F1 de aproximadamente 10,1 % respecto a C=1. El baseline de validación obtiene 0,0050 de Macro-F1 y 10,82 % de Accuracy. La representación contiene información discriminativa, aunque las clases minoritarias siguen siendo difíciles de reconocer.

### 5.4. Red neuronal MLP y optimización

La MLP inicial recibe 200 características, tiene dos capas ocultas de 128 y 64 neuronas con ReLU y Dropout 0,2, y 39 logits de salida. Las etiquetas se codifican con `LabelEncoder` ajustado en entrenamiento. Se utiliza Adam y `CrossEntropyLoss`, que incorpora internamente LogSoftmax; la predicción se obtiene por argmax de los logits.

Para tratar el desequilibrio se estudia la ponderación $w_k=(N/(K N_k))^\alpha$, con N documentos, K clases y N_k ejemplos de la clase k. Los casos α=0, 0,5 y 1 corresponden a ponderación uniforme, suavizada y balanceada. La pérdida de cada lote es la suma de las entropías cruzadas ponderadas dividida entre la suma de los pesos de sus ejemplos. En L2, biological sciences cuenta con 2.425 ejemplos de entrenamiento y other medical sciences con 6: la relación de pesos balanceados es 404,17, reducida a 20,10 con la raíz cuadrada.

La MLP inicial (36.519 parámetros) alcanza su mejor Macro-F1 de validación en la época 25 (0,286259; Accuracy 37,23 %). La pérdida de validación alcanza su mínimo en la época 5 (2,4582) y aumenta después, mientras disminuye la de entrenamiento, señal de sobreajuste. Se selecciona por Macro-F1 y no por pérdida: una predicción errónea más confiada puede incrementar la entropía cruzada sin alterar la clase predicha.

![Curvas de pérdida de la MLP inicial](word2vec/figures/evolucion_loss_MLP.png)

![Evolución del Macro-F1 durante el entrenamiento](word2vec/figures/evolucion_f1_MLP.png)

#### 5.4.1. Búsqueda secuencial de hiperparámetros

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

![Evolución global de la optimización](word2vec/figures/evolucion_global_optimizacion_MLP.png)

![Arquitectura de la MLP optimizada](word2vec/figures/arquitectura_MLP_optimizada.png)

[Resultados detallados de optimización](word2vec/results/resumen_optimizacion_MLP.csv) · [Configuración final](word2vec/results/config_mlp_optimizada.json)

#### 5.4.2. Estabilidad frente a la semilla

Con Word2Vec fijo se repite el entrenamiento de la MLP optimizada con tres semillas.

| Semilla | Mejor época | Macro-F1 | Accuracy |
|---:|---:|---:|---:|
| 42 | 21 | 0,333939 | 0,450073 |
| 123 | 14 | 0,319084 | 0,444653 |
| 2026 | 18 | 0,319897 | 0,440901 |
| Media | — | 0,324307 | 0,445209 |
| Desviación típica muestral | — | 0,008352 | 0,004611 |

Las tres ejecuciones superan la LR optimizada en validación. Se conserva la semilla 42, utilizada durante la optimización, antes de evaluar test. Tres ejecuciones permiten un análisis descriptivo, no una inferencia robusta sobre la variabilidad del entrenamiento completo.

### 5.5. Evaluación final L2

| Modelo | Macro-F1 validación | Macro-F1 test | Accuracy test | Aciertos | Errores |
|---|---:|---:|---:|---:|---:|
| Baseline | 0,0050 | 0,005014 | 10,84 % | 520 | 4.278 |
| LR optimizada | 0,286842 | 0,295269 | 39,10 % | 1.876 | 2.922 |
| **MLP optimizada** | **0,333939** | **0,328417** | **44,75 %** | **2.147** | **2.651** |

![Comparación Macro-F1 en test](word2vec/figures/comparacion_test_Word2Vec_macro_f1.png)

La MLP mejora 3,31 pp en Macro-F1 y 5,65 pp en Accuracy frente a LR, con 271 aciertos netos adicionales y una reducción relativa del error del 9,27 %. La caída de Macro-F1 de validación a test es de 0,55 pp para la MLP, mientras LR mejora 0,84 pp. No se reajustan los modelos con estos resultados.

#### 5.5.1. Incertidumbre estadística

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

![Comparación bootstrap pareada](word2vec/figures/bootstrap_comparacion_pareada.png)

Ambos intervalos de las diferencias excluyen cero, lo que respalda la mejora de la MLP. El solapamiento de los intervalos individuales de Macro-F1 no invalida el contraste pareado. El análisis es condicional a los modelos entrenados y supone documentos aproximadamente independientes; no incorpora la variabilidad del entrenamiento ni resuelve la escasez de muestras de algunas clases.

#### 5.5.2. Rendimiento por categoría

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

![F1 por categoría](word2vec/figures/comparacion_f1_por_categoria.png)

La correlación de Spearman entre frecuencia de entrenamiento y F1 es 0,891476 para LR y 0,868597 para MLP (p < 0,000001 en ambos casos). Para la frecuencia frente a la mejora de F1 se obtiene ρ=0,042006 (p=0,799569): no se detecta una relación monótona. Estos resultados son exploratorios y no prueban causalidad ni independencia. Las mejoras de clases con muy pocos ejemplos deben interpretarse con cautela.

![Frecuencia y rendimiento](word2vec/figures/frecuencia_rendimiento_Word2Vec.png)

[Resultados de las 39 categorías](word2vec/results/metricas_por_categoria_Word2Vec.csv) · [Correlaciones](word2vec/results/correlacion_frecuencia_rendimiento.csv)

### 5.6. Análisis jerárquico y clasificación L1

Se reconstruye la correspondencia L2→L1 mediante los códigos EuroSciVoc. La memoria original documenta la comprobación de las 39 correspondencias con `full_code` y `full_path` de `SciVocCodes.xlsx`. La tabla resultante se conserva en [jerarquia_EuroSciVoc.csv](word2vec/results/jerarquia_EuroSciVoc.csv).

| Rama L1 | Categorías L2 |
|---|---:|
| Medical and health sciences | 5 |
| Natural sciences | 6 |
| Engineering and technology | 11 |
| Agricultural sciences | 4 |
| Social sciences | 8 |
| Humanities | 5 |

Se construyen matrices de confusión absolutas y normalizadas por filas, ordenadas por ramas. La diagonal representa aciertos exactos, los bloques diagonales fuera de la diagonal representan errores entre hermanas y los bloques restantes representan errores entre ramas. Se usan escalas comunes para comparar clasificadores.

![Matriz normalizada MLP](word2vec/figures/matriz_confusion_MLP_normalizada.png)

| Tipo de predicción | LR | MLP |
|---|---:|---:|
| Aciertos exactos | 1.876 | 2.147 |
| Errores entre hermanas | 1.027 | 943 |
| Errores entre ramas | 1.895 | 1.708 |
| Total errores | 2.922 | 2.651 |
| Accuracy L1 agrupada | 60,50 % | 64,40 % |

![Errores jerárquicos](word2vec/figures/comparacion_errores_jerarquicos.png)

La MLP reduce ambos tipos de error (8,18 % y 9,87 %, respectivamente). La proporción de errores entre hermanas permanece similar (35,15 % frente a 35,57 %). Destacan biological sciences → basic medicine (50), computer and information sciences → electrical engineering, electronic engineering, information engineering (45) y clinical medicine → basic medicine (39). La proximidad temática y la multidisciplinariedad son explicaciones plausibles, no verificadas individualmente.

#### 5.6.1. Clasificación directa frente a agrupación

Se entrena otra MLP con arquitectura 200→256→128→6, los mismos hiperparámetros y pesos suavizados recalculados para L1. Se selecciona la época 11 (Macro-F1 de validación 0,602521; Accuracy 64,60 %). Se compara con la agrupación de la clase L2 predicha mediante argmax, no con la suma de probabilidades por rama.

| Modelo | Macro-F1 test | Accuracy test | Aciertos |
|---|---:|---:|---:|
| Baseline L1 | 0,093840 | 0,391830 | 1.880 |
| MLP L2 agrupada | 0,604065 | 0,644018 | 3.090 |
| MLP L1 directa | 0,603341 | 0,648187 | 3.110 |

![Comparación L1](word2vec/figures/comparacion_final_L1.png)

Bootstrap pareado (2.000 réplicas), diferencia directa − agrupada:

| Métrica | Diferencia (pp) | IC 95 % (pp) |
|---|---:|---|
| Macro-F1 | −0,0724 | [−1,3882; +1,3839] |
| Accuracy | +0,4168 | [−0,6253; +1,5423] |

Los intervalos contienen cero: no hay evidencia suficiente de superioridad de una estrategia, lo cual no demuestra equivalencia. La agrupación permite ofrecer dos granularidades con un único clasificador L2. Las métricas L1 y L2 corresponden a problemas distintos y no deben interpretarse como una mejora del mismo problema de clasificación.

### 5.7. Migración a GitHub y reproducibilidad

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

#### 5.7.1. Instalación y datos

Desde la raíz del repositorio, en Windows CMD:

```cmd
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r word2vec\requirements.txt
```

El entorno local comprobado utiliza NumPy 2.2.6, SciPy 1.15.3, Gensim 4.4.0, pandas 2.2.3, scikit-learn 1.6.1 y PyTorch 2.6.0 (CPU). Las versiones compatibles se recogen en `requirements.txt`; no se presentan como una reconstrucción exacta del entorno original de Colab. Si se desea instalar explícitamente PyTorch CPU: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.

Para evaluar y entrenar, colocar las particiones originales `train.csv`, `validation.csv` y `test.csv` en `data/`. Los scripts requieren las columnas `summary` y `label_l2`; la correspondencia L1 se carga desde `word2vec/results/jerarquia_EuroSciVoc.csv`. Los CSV de datos, el entorno virtual y los modelos regenerados se excluyen mediante `.gitignore`. La generación de las particiones a partir del dataset bruto depende del preprocesamiento común del grupo y no está implementada en estos tres scripts.

#### 5.7.2. `predict.py`: inferencia individual

Carga Word2Vec y el escalador, tokeniza el resumen, calcula el vector medio y aplica el clasificador seleccionado. Devuelve la categoría y la cobertura del vocabulario. Si no reconoce ningún token, rechaza la entrada individual en lugar de emitir una predicción sin información léxica.
# CORDIS — Clasificación temática de proyectos de investigación

**Procesamiento de Datos · Máster en Ingeniería de Telecomunicación · Universidad Carlos III de Madrid**

Informe del proyecto final. Se estudia la clasificación multiclase de resúmenes de proyectos de investigación financiados por la Unión Europea (Horizonte 2020) mediante diferentes representaciones textuales y modelos de aprendizaje automático.

## Índice

1. [Planteamiento del problema](#1-planteamiento-del-problema)
2. [Conjunto de datos y análisis exploratorio](#2-conjunto-de-datos-y-an%C3%A1lisis-exploratorio)
3. [Protocolo experimental común](#3-protocolo-experimental-com%C3%BAn)
4. [Representación TF-IDF](#4-representaci%C3%B3n-tf-idf)
5. [Representación Word2Vec](#5-representaci%C3%B3n-word2vec)
6. [Embeddings contextuales](#6-embeddings-contextuales)
7. [Fine-tuning de un Transformer](#7-fine-tuning-de-un-transformer)
8. [Comparación global y discusión](#8-comparaci%C3%B3n-global-y-discusi%C3%B3n)
9. [Extensiones: jerarquía EuroSciVoc y aportación del texto](#9-extensiones-jerarqu%C3%ADa-euroscivoc-y-aportaci%C3%B3n-del-texto)
10. [Conclusiones y limitaciones globales](#10-conclusiones-y-limitaciones-globales)
11. [Reproducibilidad y contribuciones](#11-reproducibilidad-y-contribuciones)

## 1. Planteamiento del problema

El objetivo es predecir la categoría temática EuroSciVoc de un proyecto a partir de su resumen (`summary`). El problema principal se formula a nivel L2, con 39 categorías en el conjunto utilizado por Word2Vec; se estudia también la clasificación L1 en seis ramas. Se comparan TF-IDF, Word2Vec y embeddings contextuales con clasificadores supervisados, así como un Transformer adaptado mediante fine-tuning. El estudio adicional analiza si la estructura jerárquica mejora la clasificación L2.

## 2. Conjunto de datos y análisis exploratorio

El fichero original `projects.xlsx` contiene **35.378** registros de proyectos Horizonte 2020, según el enunciado. La taxonomía se proporciona en `SciVocCodes.xlsx`. Los datos proceden de [CORDIS, portal de datos de la Unión Europea](https://data.europa.eu/data/datasets/cordish2020projects).

El notebook de preparación del proyecto utiliza la columna `euroSciVocCode` para obtener una etiqueta de nivel 2 por proyecto: recorre los códigos anotados en su orden original y selecciona el ancestro L2 del primer término con correspondencia válida en la taxonomía. Se descartan proyectos sin etiqueta válida. El conjunto de trabajo utilizado en los experimentos contiene **31.982 proyectos**, distribuidos en **39 clases L2**.

El análisis exploratorio estudia la longitud de los resúmenes, el desequilibrio entre categorías, el año de inicio y los países coordinadores. La distribución desigual de clases motiva utilizar **macro-F1** como métrica principal, junto con accuracy y el rendimiento por clase. El código de la fase de exploración y generación de particiones debe formar parte de los materiales reproducibles del repositorio; las figuras concretas de esa fase solo se incorporarán cuando estén disponibles y se haya verificado su ruta. No se distribuyen los archivos Excel originales.

## 3. Protocolo experimental común

Los experimentos emplean tres particiones fijas: **22.387 proyectos de entrenamiento (70 %)**, **4.797 de validación (15 %)** y **4.798 de test (15 %)**. En el notebook común se generan mediante dos llamadas a `train_test_split` de Scikit-learn, con `random_state=42` y estratificación por `label_l2_code`: primero se reserva el 30 % y después se divide ese subconjunto al 50 % para validación y test. El código exporta `train.csv`, `validation.csv` y `test.csv`.

Se utiliza **macro-F1** como métrica principal, por el desequilibrio entre las 39 categorías L2; accuracy y métricas por clase aportan información complementaria. Los hiperparámetros se eligen con validación y test se reserva para la evaluación final. Los intervalos bootstrap evalúan la incertidumbre condicionada a los modelos entrenados.

Las comparaciones globales usan los tamaños de partición indicados por los responsables de cada representación. Para una comparación pareada rigurosa entre modelos de distintas representaciones también se requiere comprobar que coincidan los `projectID` y las etiquetas fila a fila; esa verificación cruzada no queda acreditada por el mero hecho de tener el mismo número de registros.

## 4. Representación TF-IDF

Documentación específica: [README de TF-IDF](tfidf/README.md). Código en [notebooks](tfidf/notebooks/) y [scripts reproducibles](tfidf/INSTRUCCIONES.md).

### 4.1. Objetivo, datos y preprocesamiento

Se estudia la clasificación de resúmenes de proyectos CORDIS en 39 categorías EuroSciVoc de nivel 2, y se realiza un experimento de control sobre seis categorías de nivel 1. Además se desarrolla la extensión «¿Qué aporta el texto?» del apartado 5 del enunciado. La documentación técnica específica se conserva en [tfidf/README.md](tfidf/README.md).

| **Partición**        | **Número de proyectos** | **Uso**                              |
|----------------------|-------------------------|--------------------------------------|
| Entrenamiento (70 %) | 22.387                  | Ajuste de preprocesamiento y modelos |
| Validación (15 %)    | 4.797                   | Selección de hiperparámetros         |
| Test (15 %)          | 4.798                   | Evaluación final                     |

Los textos de la columna summary se convirtieron a minúsculas, se tokenizaron mediante la expresión regular [a-zA-Z]+, se eliminaron stopwords inglesas de NLTK y términos de dos caracteres o menos, y se aplicó SnowballStemmer en inglés. Los tokens resultantes se unieron de nuevo en un documento. No se utilizaron las etiquetas para calcular las características.

| **Parámetro TF-IDF** | **Valor**          |
|----------------------|--------------------|
| min_df               | 5                  |
| max_df               | 0,5                |
| ngram_range          | (1, 1)             |
| sublinear_tf         | True               |
| Ajuste               | Solo entrenamiento |

El vocabulario contiene 13.248 términos. Las matrices resultantes tienen dimensiones 22.387 × 13.248 (train), 4.797 × 13.248 (validación) y 4.798 × 13.248 (test). Para validación y test se usó transform sin recalcular el vocabulario ni los pesos IDF.

### 4.2. Regresión logística L2

Se entrenó una regresión logística multinomial de Scikit-learn y se compararon varios valores de C. El criterio de selección fue el macro-F1 en validación. Se seleccionó C = 5, que obtuvo accuracy = 0,5097 y macro-F1 = 0,3567 en validación.

### 4.3. SVM lineal L2

Se entrenó LinearSVC sobre exactamente las mismas matrices TF-IDF; se evaluaron C = 0,1; 1; 5; 10 mediante el conjunto de validación. C = 1 alcanzó el mejor macro-F1 de validación (0,3565), pese a que C = 0,1 consiguió mayor accuracy.

| **C** | **Accuracy (val.)** | **Macro-F1 (val.)** |
|-------|---------------------|---------------------|
| 0,1   | 0,5189              | 0,3390              |
| 1     | 0,4978              | 0,3565              |
| 5     | 0,4526              | 0,3229              |
| 10    | 0,4349              | 0,3124              |

### 4.4. Evaluación en test e incertidumbre

| **Modelo**          | **Accuracy** | **Macro-Prec.** | **Macro-Recall** | **Macro-F1** | **Weighted-F1** |
|---------------------|--------------|-----------------|------------------|--------------|-----------------|
| Regresión logística | 0,5177       | 0,4103          | 0,3282           | 0,3502       | 0,5077          |
| SVM lineal          | 0,5083       | 0,4133          | 0,3360           | 0,3575       | 0,4994          |

La regresión logística obtuvo más aciertos globales, mientras que la SVM lineal presentó una ventaja pequeña de macro-F1. No se interpreta esta diferencia como concluyente sin un análisis pareado. Se conservaron informes por clase, matrices de confusión y predicciones individuales para analizar errores.

| **Modelo**          | **IC 95 % accuracy** | **IC 95 % macro-F1** |
|---------------------|----------------------|----------------------|
| Regresión logística | [0,5038; 0,5321]   | [0,3294; 0,3675]   |
| SVM lineal          | [0,4944; 0,5223]   | [0,3300; 0,3769]   |

![matriz confusion rl](tfidf/figures/matriz_confusion_rl.png)

*Matriz de confusión normalizada, TF-IDF + regresión logística (39 clases).*

### 4.5. Clasificación L1 en seis áreas

Se mantuvieron las mismas matrices de TF-IDF y particiones y se reagruparon las clases en seis áreas de primer nivel. Con LinearSVC, C = 1 fue elegido por el macro-F1 en validación (0,5985). Esta correspondencia jerárquica utilizada en el notebook debe contrastarse con el archivo oficial SciVocCodes.xlsx antes de la entrega.

| **Métrica**      | **Nivel 2, SVM**   | **Nivel 1, SVM**   |
|------------------|--------------------|--------------------|
| Accuracy         | 0,5083             | 0,6732             |
| Macro-F1         | 0,3575             | 0,6278             |
| Weighted-F1      | 0,4994             | 0,6711             |
| IC 95 % macro-F1 | [0,3300; 0,3769] | [0,6053; 0,6499] |

| **Categoría nivel 1**       | **Soporte** | **F1** |
|-----------------------------|-------------|--------|
| Agricultural sciences       | 97          | 0,450  |
| Engineering and technology  | 994         | 0,640  |
| Humanities                  | 171         | 0,638  |
| Medical and health sciences | 770         | 0,706  |
| Natural sciences            | 1.880       | 0,711  |
| Social sciences             | 886         | 0,622  |

Natural sciences y Medical and health sciences presentan los F1 más altos. Agricultural sciences tiene el rendimiento más bajo y solo 97 proyectos en test, y se confunde especialmente con Natural sciences e ingeniería. Las mejoras de nivel 1 no significan que los F1 macro sean directamente comparables: cambian el número de clases y la dificultad.

![matriz confusion svm l1](tfidf/figures/matriz_confusion_svm_l1.png)

*Matriz de confusión normalizada, TF-IDF + SVM (6 clases).*

### 4.6. Conclusiones y limitaciones de TF-IDF

TF-IDF permitió obtener clasificadores de referencia sólidos para la clasificación temática en 39 categorías. La SVM lineal mejoró ligeramente el macro-F1 respecto a regresión logística, y el experimento de seis categorías produjo métricas superiores al reducir la granularidad. En la extensión, los resúmenes aportaron mucha más información predictiva que los cinco metadatos seleccionados; la combinación no demostró una mejora estadísticamente concluyente. La interpretación está condicionada por el desbalance, la naturaleza parcialmente multietiqueta del problema y las decisiones de preprocesamiento y optimización.

### 4.7. Reproducibilidad y ficheros

La estructura publicada en [`tfidf/`](tfidf/) contiene los notebooks `TF_RL.ipynb`, `TF_SVM.ipynb` y `Extension_TF_IDF.ipynb`, los resultados separados por experimento, las figuras y los scripts `train.py`, `evaluate.py`, `predict.py` y `common.py`. Las dependencias figuran en [`requirements.txt`](tfidf/requirements.txt) y los pasos detallados en [`INSTRUCCIONES.md`](tfidf/INSTRUCCIONES.md).

Para ejecutar los scripts, se necesitan localmente `data/train.csv`, `data/validation.csv` y `data/test.csv`, generados mediante el preprocesamiento común. No se incluyen los datos fuente en GitHub. El procedimiento de partición común se describe en el apartado 3; para reproducirlo desde los Excel fuente es necesario disponer del notebook EDA y sus archivos de entrada locales.

La regresión logística se entrenó y evaluó desde Windows (Python 3.11) sin Colab. En esa reproducción se obtuvieron 13.248 términos y, en test, **Accuracy = 0,5177157** y **Macro-F1 = 0,3501238**, frente a 0,5177 y 0,3502 de los resultados originales. **No se ha verificado todavía de extremo a extremo con los scripts locales la SVM ni la extensión.** Los parámetros finales se utilizan en los scripts sin repetir la búsqueda de hiperparámetros ni el bootstrap de los notebooks.


## 5. Representación Word2Vec

Documentación específica: [README de Word2Vec](word2vec/README.md).

### 5.1. Objetivo y metodología

Se estudia la capacidad de Word2Vec para representar los resúmenes de proyectos europeos y clasificarlos según EuroSciVoc. Se comparan un baseline mayoritario, regresión logística (LR) y una red neuronal propia (MLP) implementada en PyTorch. El problema principal comprende 39 categorías de segundo nivel (L2); adicionalmente se estudian las seis ramas de primer nivel (L1).

| Partición | Proyectos | Uso |
| --- | --- | --- |
| Entrenamiento (70 %) | 22.387 | Ajuste de representaciones y clasificadores |
| Validación (15 %) | 4.797 | Selección de hiperparámetros y épocas |
| Test (15 %) | 4.798 | Evaluación final |

Se utiliza Macro-F1 como criterio principal, por el fuerte desequilibrio entre clases, y Accuracy como métrica complementaria. Macro-F1 es la media no ponderada del F1 de las clases, donde $F1=2PR/(P+R)$; Accuracy es la proporción de predicciones correctas. El baseline predice siempre la clase más frecuente del entrenamiento. El test no interviene en la selección de configuraciones.

### 5.2. Representación Word2Vec

Se aplica `gensim.utils.simple_preprocess` a los resúmenes: minúsculas, tokenización y filtrado por longitud, sin eliminar stopwords ni lematizar. Se entrena Word2Vec exclusivamente con el corpus de entrenamiento, mediante Skip-gram, que aprende a predecir palabras del contexto a partir de una palabra central. Se elige un modelo propio para adaptar el vocabulario al dominio científico del corpus; no se realiza una comparación experimental con embeddings preentrenados externos.

| Hiperparámetro | Valor |
| --- | --- |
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
| --- | --- | --- |
| Entrenamiento | 98,37 % | 0 |
| Validación | 97,71 % | 0 |
| Test | 97,72 % | 1 |

Se ajusta `StandardScaler` únicamente en entrenamiento y se aplica la misma transformación a las otras particiones. Las matrices finales tienen dimensiones 22.387 × 200, 4.797 × 200 y 4.798 × 200. La cobertura elevada no garantiza separabilidad temática: el promedio pierde el orden de las palabras y diluye información específica del contexto.

### 5.3. Regresión logística

Se emplea `LogisticRegression(class_weight="balanced", max_iter=2000, random_state=42)`. La ponderación compensa el desequilibrio y la regularización se selecciona mediante Macro-F1 de validación.

| C | Macro-F1 | Accuracy |
| --- | --- | --- |
| 0,001 | 0,2796 | 0,3575 |
| **0,01** | **0,2868** | **0,3763** |
| 0,1 | 0,2767 | 0,3744 |
| 1 | 0,2605 | 0,3629 |
| 10 | 0,2575 | 0,3609 |

Se selecciona C=0,01, con una mejora relativa del Macro-F1 de aproximadamente 10,1 % respecto a C=1. El baseline de validación obtiene 0,0050 de Macro-F1 y 10,82 % de Accuracy. La representación contiene información discriminativa, aunque las clases minoritarias siguen siendo difíciles de reconocer.

### 5.4. Red neuronal MLP y optimización

La MLP inicial recibe 200 características, tiene dos capas ocultas de 128 y 64 neuronas con ReLU y Dropout 0,2, y 39 logits de salida. Las etiquetas se codifican con `LabelEncoder` ajustado en entrenamiento. Se utiliza Adam y `CrossEntropyLoss`, que incorpora internamente LogSoftmax; la predicción se obtiene por argmax de los logits.

Para tratar el desequilibrio se estudia la ponderación $w_k=(N/(K N_k))^\alpha$, con N documentos, K clases y N\_k ejemplos de la clase k. Los casos α=0, 0,5 y 1 corresponden a ponderación uniforme, suavizada y balanceada. La pérdida de cada lote es la suma de las entropías cruzadas ponderadas dividida entre la suma de los pesos de sus ejemplos. En L2, biological sciences cuenta con 2.425 ejemplos de entrenamiento y other medical sciences con 6: la relación de pesos balanceados es 404,17, reducida a 20,10 con la raíz cuadrada.

La MLP inicial (36.519 parámetros) alcanza su mejor Macro-F1 de validación en la época 25 (0,286259; Accuracy 37,23 %). La pérdida de validación alcanza su mínimo en la época 5 (2,4582) y aumenta después, mientras disminuye la de entrenamiento, señal de sobreajuste. Se selecciona por Macro-F1 y no por pérdida: una predicción errónea más confiada puede incrementar la entropía cruzada sin alterar la clase predicha.

[![Curvas de pérdida de la MLP inicial](word2vec/figures/evolucion_loss_MLP.png)](word2vec/figures/evolucion_loss_MLP.png)

[![Evolución del Macro-F1 durante el entrenamiento](word2vec/figures/evolucion_f1_MLP.png)](word2vec/figures/evolucion_f1_MLP.png)

#### 5.4.1. Búsqueda secuencial de hiperparámetros

Cada etapa conserva la mejor configuración anterior y modifica un hiperparámetro. Se mantienen los embeddings y las particiones; no es una búsqueda exhaustiva ni permite atribuir efectos independientes a cada parámetro.

| Etapa | Candidatos (Macro-F1 de validación) | Selección |
| --- | --- | --- |
| Dropout | 0: 0,2906; 0,2: 0,2863; 0,4: 0,2681; 0,5: 0,2465 | 0 |
| Weight decay | 0: 0,2906; 0,0001: 0,2843; 0,001: 0,2880 | 0 |
| Ponderación | Uniforme: 0,2907; suavizada: 0,3133; balanceada: 0,2906 | Suavizada |
| Capas ocultas | 64→32: 0,3129; 128→64: 0,3133; 256→128: 0,3221 | 256→128 |
| Learning rate | 0,0005: 0,3330; 0,001: 0,3221; 0,002: 0,3091 | 0,0005 |
| Batch size | 64: 0,3243; 128: 0,3330; 256: 0,3339 | 256 |

La ponderación suavizada aporta el mayor incremento en esta secuencia (+2,266 puntos porcentuales, pp). El batch de 256 obtiene el mejor Macro-F1 y reduce el tiempo de entrenamiento de 31,77 a 20,91 s respecto al batch de 128 en el entorno original. No se observa beneficio de Dropout ni weight decay entre las alternativas probadas.

| Configuración | Inicial | Optimizada |
| --- | --- | --- |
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

[![Evolución global de la optimización](word2vec/figures/evolucion_global_optimizacion_MLP.png)](word2vec/figures/evolucion_global_optimizacion_MLP.png)

[![Arquitectura de la MLP optimizada](word2vec/figures/arquitectura_MLP_optimizada.png)](word2vec/figures/arquitectura_MLP_optimizada.png)

[Resultados detallados de optimización](word2vec/results/resumen_optimizacion_MLP.csv) · [Configuración final](word2vec/results/config_mlp_optimizada.json)

#### 5.4.2. Estabilidad frente a la semilla

Con Word2Vec fijo se repite el entrenamiento de la MLP optimizada con tres semillas.

| Semilla | Mejor época | Macro-F1 | Accuracy |
| --- | --- | --- | --- |
| 42 | 21 | 0,333939 | 0,450073 |
| 123 | 14 | 0,319084 | 0,444653 |
| 2026 | 18 | 0,319897 | 0,440901 |
| Media | — | 0,324307 | 0,445209 |
| Desviación típica muestral | — | 0,008352 | 0,004611 |

Las tres ejecuciones superan la LR optimizada en validación. Se conserva la semilla 42, utilizada durante la optimización, antes de evaluar test. Tres ejecuciones permiten un análisis descriptivo, no una inferencia robusta sobre la variabilidad del entrenamiento completo.

### 5.5. Evaluación final L2

| Modelo | Macro-F1 validación | Macro-F1 test | Accuracy test | Aciertos | Errores |
| --- | --- | --- | --- | --- | --- |
| Baseline | 0,0050 | 0,005014 | 10,84 % | 520 | 4.278 |
| LR optimizada | 0,286842 | 0,295269 | 39,10 % | 1.876 | 2.922 |
| **MLP optimizada** | **0,333939** | **0,328417** | **44,75 %** | **2.147** | **2.651** |

[![Comparación Macro-F1 en test](word2vec/figures/comparacion_test_Word2Vec_macro_f1.png)](word2vec/figures/comparacion_test_Word2Vec_macro_f1.png)

La MLP mejora 3,31 pp en Macro-F1 y 5,65 pp en Accuracy frente a LR, con 271 aciertos netos adicionales y una reducción relativa del error del 9,27 %. La caída de Macro-F1 de validación a test es de 0,55 pp para la MLP, mientras LR mejora 0,84 pp. No se reajustan los modelos con estos resultados.

#### 5.5.1. Incertidumbre estadística

Se realiza bootstrap pareado con 2.000 remuestreos de 4.798 documentos con reemplazo (semilla 42). En cada réplica se utilizan los mismos índices para ambos clasificadores y se calcula Macro-F1 con las 39 clases fijas y `zero_division=0`. Los IC del 95 % se estiman mediante los percentiles 2,5 y 97,5.

| Modelo | IC 95 % Macro-F1 | IC 95 % Accuracy |
| --- | --- | --- |
| Baseline | [0,004655; 0,005377] | [0,099833; 0,117132] |
| LR | [0,279831; 0,308374] | [0,377241; 0,404544] |
| MLP | [0,303618; 0,347693] | [0,432680; 0,461031] |



| Diferencia MLP − LR | Observada (pp) | Error estándar (pp) | IC 95 % (pp) |
| --- | --- | --- | --- |
| Macro-F1 | +3,31 | 0,94 | [+1,36; +4,96] |
| Accuracy | +5,65 | 0,56 | [+4,56; +6,67] |

[![Comparación bootstrap pareada](word2vec/figures/bootstrap_comparacion_pareada.png)](word2vec/figures/bootstrap_comparacion_pareada.png)

Ambos intervalos de las diferencias excluyen cero, lo que respalda la mejora de la MLP. El solapamiento de los intervalos individuales de Macro-F1 no invalida el contraste pareado. El análisis es condicional a los modelos entrenados y supone documentos aproximadamente independientes; no incorpora la variabilidad del entrenamiento ni resuelve la escasez de muestras de algunas clases.

#### 5.5.2. Rendimiento por categoría

La MLP mejora el F1 en 27 de las 39 categorías, empeora en 10 y mantiene 2. La mediana pasa de 0,2857 a 0,3617. Algunos resultados representativos son:

| Categoría | Test | F1 LR | F1 MLP |
| --- | --- | --- | --- |
| Physical sciences | 392 | 0,5148 | 0,5641 |
| Biological sciences | 520 | 0,4845 | 0,5493 |
| Mathematics | 140 | 0,5436 | 0,5305 |
| Clinical medicine | 283 | 0,4471 | 0,5247 |
| Environmental engineering | 304 | 0,4699 | 0,5091 |
| Environmental biotechnology | 4 | 0,0465 | 0,3333 |
| Other humanities | 9 | 0,1224 | 0,0000 |
| Other medical sciences | 1 | 0,0000 | 0,0000 |
| Veterinary sciences | 3 | 0,0000 | 0,0000 |

[![F1 por categoría](word2vec/figures/comparacion_f1_por_categoria.png)](word2vec/figures/comparacion_f1_por_categoria.png)

La correlación de Spearman entre frecuencia de entrenamiento y F1 es 0,891476 para LR y 0,868597 para MLP (p < 0,000001 en ambos casos). Para la frecuencia frente a la mejora de F1 se obtiene ρ=0,042006 (p=0,799569): no se detecta una relación monótona. Estos resultados son exploratorios y no prueban causalidad ni independencia. Las mejoras de clases con muy pocos ejemplos deben interpretarse con cautela.

[![Frecuencia y rendimiento](word2vec/figures/frecuencia_rendimiento_Word2Vec.png)](word2vec/figures/frecuencia_rendimiento_Word2Vec.png)

[Resultados de las 39 categorías](word2vec/results/metricas_por_categoria_Word2Vec.csv) · [Correlaciones](word2vec/results/correlacion_frecuencia_rendimiento.csv)

### 5.6. Análisis jerárquico y clasificación L1

Se reconstruye la correspondencia L2→L1 mediante los códigos EuroSciVoc. La memoria original documenta la comprobación de las 39 correspondencias con `full_code` y `full_path` de `SciVocCodes.xlsx`. La tabla resultante se conserva en [jerarquia\_EuroSciVoc.csv](word2vec/results/jerarquia_EuroSciVoc.csv).

| Rama L1 | Categorías L2 |
| --- | --- |
| Medical and health sciences | 5 |
| Natural sciences | 6 |
| Engineering and technology | 11 |
| Agricultural sciences | 4 |
| Social sciences | 8 |
| Humanities | 5 |

Se construyen matrices de confusión absolutas y normalizadas por filas, ordenadas por ramas. La diagonal representa aciertos exactos, los bloques diagonales fuera de la diagonal representan errores entre hermanas y los bloques restantes representan errores entre ramas. Se usan escalas comunes para comparar clasificadores.

[![Matriz normalizada MLP](word2vec/figures/matriz_confusion_MLP_normalizada.png)](word2vec/figures/matriz_confusion_MLP_normalizada.png)

| Tipo de predicción | LR | MLP |
| --- | --- | --- |
| Aciertos exactos | 1.876 | 2.147 |
| Errores entre hermanas | 1.027 | 943 |
| Errores entre ramas | 1.895 | 1.708 |
| Total errores | 2.922 | 2.651 |
| Accuracy L1 agrupada | 60,50 % | 64,40 % |

[![Errores jerárquicos](word2vec/figures/comparacion_errores_jerarquicos.png)](word2vec/figures/comparacion_errores_jerarquicos.png)

La MLP reduce ambos tipos de error (8,18 % y 9,87 %, respectivamente). La proporción de errores entre hermanas permanece similar (35,15 % frente a 35,57 %). Destacan biological sciences → basic medicine (50), computer and information sciences → electrical engineering, electronic engineering, information engineering (45) y clinical medicine → basic medicine (39). La proximidad temática y la multidisciplinariedad son explicaciones plausibles, no verificadas individualmente.

#### 5.6.1. Clasificación directa frente a agrupación

Se entrena otra MLP con arquitectura 200→256→128→6, los mismos hiperparámetros y pesos suavizados recalculados para L1. Se selecciona la época 11 (Macro-F1 de validación 0,602521; Accuracy 64,60 %). Se compara con la agrupación de la clase L2 predicha mediante argmax, no con la suma de probabilidades por rama.

| Modelo | Macro-F1 test | Accuracy test | Aciertos |
| --- | --- | --- | --- |
| Baseline L1 | 0,093840 | 0,391830 | 1.880 |
| MLP L2 agrupada | 0,604065 | 0,644018 | 3.090 |
| MLP L1 directa | 0,603341 | 0,648187 | 3.110 |

[![Comparación L1](word2vec/figures/comparacion_final_L1.png)](word2vec/figures/comparacion_final_L1.png)

Bootstrap pareado (2.000 réplicas), diferencia directa − agrupada:

| Métrica | Diferencia (pp) | IC 95 % (pp) |
| --- | --- | --- |
| Macro-F1 | −0,0724 | [−1,3882; +1,3839] |
| Accuracy | +0,4168 | [−0,6253; +1,5423] |

Los intervalos contienen cero: no hay evidencia suficiente de superioridad de una estrategia, lo cual no demuestra equivalencia. La agrupación permite ofrecer dos granularidades con un único clasificador L2. Las métricas L1 y L2 corresponden a problemas distintos y no deben interpretarse como una mejora del mismo problema de clasificación.

### 5.7. Migración a GitHub y reproducibilidad

El desarrollo experimental se realizó en Google Colab. Para independizar la ejecución del notebook y de Google Drive, se exportaron los modelos originales, escalador, codificadores, resultados y figuras y se implementaron tres scripts Python ejecutables desde terminal. Se verificaron en Windows con Python 3.11 y un entorno virtual. Los modelos originales se conservan sin cambios.

```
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

#### 5.7.1. Instalación y datos

Desde la raíz del repositorio, en Windows CMD:

```
py -3.11 -m venv .venv
.venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r word2vec\requirements.txt
```

El entorno local comprobado utiliza NumPy 2.2.6, SciPy 1.15.3, Gensim 4.4.0, pandas 2.2.3, scikit-learn 1.6.1 y PyTorch 2.6.0 (CPU). Las versiones compatibles se recogen en `requirements.txt`; no se presentan como una reconstrucción exacta del entorno original de Colab. Si se desea instalar explícitamente PyTorch CPU: `python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu`.

Para evaluar y entrenar, colocar las particiones originales `train.csv`, `validation.csv` y `test.csv` en `data/`. Los scripts requieren las columnas `summary` y `label_l2`; la correspondencia L1 se carga desde `word2vec/results/jerarquia_EuroSciVoc.csv`. Los CSV de datos, el entorno virtual y los modelos regenerados se excluyen mediante `.gitignore`. La generación de las particiones a partir del dataset bruto depende del preprocesamiento común del grupo y no está implementada en estos tres scripts.

#### 5.7.2. `predict.py`: inferencia individual

Carga Word2Vec y el escalador, tokeniza el resumen, calcula el vector medio y aplica el clasificador seleccionado. Devuelve la categoría y la cobertura del vocabulario. Si no reconoce ningún token, rechaza la entrada individual en lugar de emitir una predicción sin información léxica.

```
python word2vec\predict.py --model mlp-l2 --text "Development of satellite communication systems and advanced radio frequency antennas."
```

Los modos disponibles son `lr` (LR L2), `mlp-l2` (MLP L2), `mlp-l1` (MLP directa L1) y `mlp-grouped` (MLP L2 agrupada a L1). Por defecto utiliza `models/`; añadir `--retrained` selecciona `models_retrained/`. La predicción individual no requiere los CSV del dataset.

#### 5.7.3. `evaluate.py`: evaluación reproducible

Carga los modelos una sola vez, reconstruye las características desde los resúmenes de test y calcula Macro-F1, Accuracy, aciertos y errores. Conserva el vector nulo previo al escalado para documentos totalmente OOV, de acuerdo con la evaluación original. Si está disponible `train.csv`, calcula también ambos baselines mayoritarios; en caso contrario los omite.

```
python word2vec\evaluate.py
python word2vec\evaluate.py --retrained
```

Admite `--test` y `--train` para indicar rutas alternativas. Guarda los resultados en `word2vec/results/evaluacion_local.csv` o `word2vec/results/evaluacion_retrained.csv`, respectivamente, sin sobrescribir las tablas experimentales originales.

#### 5.7.4. `train.py`: entrenamiento desde cero

Entrena Word2Vec exclusivamente con entrenamiento, genera los vectores, ajusta el escalador y entrena LR y ambas MLP con las configuraciones finales. Selecciona los pesos neuronales por Macro-F1 de validación durante 30 épocas y guarda modelos, codificadores e historiales en `models_retrained/`. No utiliza test ni repite la búsqueda de hiperparámetros, que queda documentada en el notebook experimental.

```
python word2vec\train.py
python word2vec\evaluate.py --retrained
```

Admite `--train`, `--validation` y `--workers`. La semilla es 42; el entrenamiento multihilo de Word2Vec y las diferencias de entorno impiden garantizar identidad numérica entre ejecuciones. Una nueva ejecución reemplaza los artefactos de `models_retrained/`, no los originales.

#### 5.7.5. Verificación experimental en Windows

La evaluación de los modelos originales reconstruyó una matriz de 4.798 × 200 y reprodujo las seis métricas originales a la precisión registrada. Posteriormente se entrenaron todos los modelos desde cero, obteniendo nuevamente un vocabulario de 28.471 palabras.

| Modelo | Macro-F1 validación original | Macro-F1 validación reentrenado |
| --- | --- | --- |
| LR L2 | 0,286842 | 0,298439 |
| MLP L2 | 0,333939 | 0,325223 |
| MLP L1 | 0,602521 | 0,603626 |

La mejor época de la MLP L2 fue nuevamente la 21; para L1 fue la 8 frente a la 11 original.

| Modelo | Macro-F1 original | Macro-F1 reentrenado | Accuracy original | Accuracy reentrenada |
| --- | --- | --- | --- | --- |
| Baseline L2 | 0,005014 | 0,005014 | 0,108378 | 0,108378 |
| LR L2 | 0,295269 | 0,290339 | 0,390996 | 0,386203 |
| MLP L2 | 0,328417 | 0,322568 | 0,447478 | 0,453314 |
| MLP L2 agrupada | 0,604065 | 0,605131 | 0,644018 | 0,649437 |
| MLP L1 directa | 0,603341 | 0,611691 | 0,648187 | 0,651521 |
| Baseline L1 | 0,093840 | 0,093840 | 0,391830 | 0,391830 |

Las diferencias en test son inferiores a 1 pp en ambas métricas. Se mantiene la ventaja de la MLP sobre LR en L2. También se verificaron los cuatro modos de inferencia original y la inferencia MLP L2 reentrenada. Estos resultados respaldan la portabilidad y reproducibilidad metodológica, sin demostrar equivalencia estadística. Los resultados oficiales siguen siendo los originales, no se selecciona el modelo en función del test reentrenado.

[Evaluación original local](word2vec/results/evaluacion_local.csv) · [Evaluación reentrenada](word2vec/results/evaluacion_retrained.csv)

### 5.8. Conclusiones y limitaciones

Word2Vec proporciona representaciones compactas de 200 dimensiones y elevada cobertura léxica. La MLP optimizada mejora significativamente a LR según el bootstrap pareado en L2, aunque persisten dificultades en clases minoritarias y disciplinas semánticamente próximas. En L1 no se detecta una diferencia estadísticamente apreciable entre entrenamiento directo y agrupación. La migración permite reutilizar y reentrenar los modelos fuera de Colab.

El promedio de embeddings no conserva el orden ni el contexto específico, la búsqueda secuencial no garantiza un óptimo global y la incertidumbre estimada no incluye toda la variabilidad del entrenamiento. La comparación con TF-IDF y Transformers, y la generación reproducible de las particiones desde el dataset bruto, corresponden a la integración común del proyecto.

**Material complementario:** [notebook experimental](word2vec/notebooks/Word2Vec.ipynb), [resultados numéricos](word2vec/results) y [figuras](word2vec/figures).

## 6. Embeddings contextuales

Se evaluó la extracción de representaciones con **`bert-base-uncased`** manteniendo congelados los pesos del codificador. De acuerdo con la documentación de la comparación del equipo, cada documento se representa mediante embeddings contextuales de **768 dimensiones**, obtenidos aplicando *mean pooling* sobre las representaciones de tokens válidos según la máscara de atención; la longitud máxima indicada es de **512 tokens**.

Se utilizaron dos clasificadores sobre estas representaciones precomputadas: regresión logística y una MLP implementada en PyTorch. Los resultados comunicados en test de nivel 2 son:

| Representación | Clasificador | Accuracy test | Macro-F1 test |
| --- | --- | ---: | ---: |
| BERT congelado | Regresión logística | 0,4591 | 0,2968 |
| BERT congelado | MLP PyTorch | 0,4654 | 0,2854 |

La MLP logra una accuracy algo mayor, mientras que la regresión logística presenta un macro-F1 ligeramente superior. Los valores proceden del documento comparativo del equipo; el procedimiento exacto de entrenamiento, validación y extracción deberá contrastarse con el notebook definitivo antes de afirmar una reproducción independiente.

## 7. Fine-tuning de un Transformer

A diferencia de extraer embeddings congelados, el **fine-tuning** adapta los parámetros de BERT a las etiquetas EuroSciVoc, con una capa de clasificación supervisada. El documento comparativo del equipo identifica el modelo como **BERT Base (`bert-base-uncased`)**.

| Nivel | Modelo | Accuracy test | Macro-F1 test |
| --- | --- | ---: | ---: |
| L2, 39 clases | BERT con fine-tuning | **0,5977** | **0,4159** |
| L1, 6 clases | BERT con fine-tuning | **0,7232** | **0,6770** |

Para L2, frente al modelo **BERT congelado + regresión logística**, el ajuste completo incrementa la accuracy de 0,4591 a 0,5977 (**+13,86 puntos porcentuales**) y el macro-F1 de 0,2968 a 0,4159 (**+0,1191 unidades de F1**). Estos son incrementos absolutos, no porcentajes relativos. Las diferencias entre sistemas no se interpretan como estadísticamente significativas sin un contraste pareado.

La evidencia actualmente incorporada recoge arquitectura general y resultados comunicados, no la configuración fina de optimización (épocas, tasa de aprendizaje, *batch size*, selección de checkpoint y semillas) ni su reproducción externa; estos detalles deben documentarse desde el código de BERT para que la sección sea plenamente auditable.

## 8. Comparación global y discusión

Los resultados siguientes combinan los experimentos comunicados por los integrantes del grupo. Para **Word2Vec y TF-IDF** se conservan las métricas obtenidas en sus experimentos; los valores de **BERT** se incorporan a partir del documento de comparación del equipo. Las comparaciones directas son descriptivas mientras no se complete la comprobación cruzada de identificadores y un análisis estadístico pareado entre las mejores representaciones.

### 8.1. Comparación L2: 39 categorías

| Representación | Clasificador | Macro-F1 test | Accuracy test |
| --- | --- | ---: | ---: |
| Baseline mayoritario (Word2Vec) | Clase más frecuente | 0,005014 | 0,108378 |
| TF-IDF | Regresión logística (C=5) | 0,3502 | 0,5177 |
| **TF-IDF** | **SVM lineal (C=1)** | **0,3575** | **0,5083** |
| Word2Vec | Regresión logística | 0,2953 | 0,3910 |
| Word2Vec | MLP PyTorch | 0,3284 | 0,4475 |
| BERT congelado | Regresión logística | 0,2968 | 0,4591 |
| BERT congelado | MLP PyTorch | 0,2854 | 0,4654 |
| **BERT** | **Fine-tuning completo** | **0,4159** | **0,5977** |

**BERT con fine-tuning** alcanza el mejor macro-F1 y la mejor accuracy en L2 entre las configuraciones evaluadas. Por macro-F1, la segunda configuración es **TF-IDF + SVM** (0,3575). En TF-IDF, regresión logística y SVM ofrecen resultados cercanos; Word2Vec mejora notablemente al utilizar la MLP frente a su regresión logística. Los clasificadores entrenados sobre BERT congelado no superan a TF-IDF en macro-F1.

### 8.2. Comparación L1: seis categorías

| Representación | Estrategia | Macro-F1 test | Accuracy test |
| --- | --- | ---: | ---: |
| Baseline mayoritario (Word2Vec) | Clase más frecuente | 0,093840 | 0,391830 |
| TF-IDF | SVM directa L1 (C=1) | 0,6278 | 0,6732 |
| Word2Vec | MLP directa L1 | 0,6033 | 0,6482 |
| Word2Vec | MLP L2 agrupada en L1 | 0,6041 | 0,6440 |
| **BERT** | **Fine-tuning L1** | **0,6770** | **0,7232** |

En L1 se mantiene el mismo orden por mejor macro-F1 reportado: **BERT fine-tuning (0,6770) > TF-IDF SVM (0,6278) > Word2Vec MLP directa (0,6033)**. Esta comparación describe tareas de seis clases; el macro-F1 L1 no es directamente comparable con el macro-F1 L2, porque cambian las etiquetas y la dificultad de clasificación. El agrupamiento TF-IDF L1 empleado se debe contrastar con la taxonomía oficial para certificar la correspondencia jerárquica.

### 8.3. Ranking de representaciones

| Nivel | 1.ª representación | 2.ª representación | 3.ª representación |
| --- | --- | --- | --- |
| L2 (39 clases) | BERT fine-tuning (0,4159) | TF-IDF SVM (0,3575) | Word2Vec MLP (0,3284) |
| L1 (6 clases) | BERT fine-tuning (0,6770) | TF-IDF SVM (0,6278) | Word2Vec MLP directa (0,6033) |

El orden observado es el mismo en ambos niveles. Este ranking refleja **las mejores configuraciones reportadas en test**, no demuestra que la representación por sí sola sea responsable de toda la diferencia: cambian también arquitecturas y procedimientos de optimización. Tampoco equivale a una prueba de significación entre métodos.

### 8.4. Análisis de errores entre categorías

La matriz de confusión normalizada de la **MLP optimizada de Word2Vec** ilustra confusiones entre categorías L2; las líneas separadoras agrupan categorías relacionadas jerárquicamente. La figura es la conservada en la documentación Word2Vec.

[![Matriz de confusión normalizada de la MLP optimizada de Word2Vec](word2vec/figures/matriz_confusion_MLP_normalizada.png)](word2vec/figures/matriz_confusion_MLP_normalizada.png)

Se aprecian dificultades para distinguir algunas subcategorías relacionadas, especialmente cuando sus resúmenes comparten vocabulario científico y tecnológico. **No se ha cuantificado aquí la proporción exacta de errores entre categorías hermanas**, por lo que la inspección visual no permite asegurar que constituyan la mayoría de los errores.

El **desbalance** también influye: las categorías con pocos ejemplos suelen presentar estimaciones menos estables y un F1 inferior. Por ejemplo, en TF-IDF SVM L1, *Agricultural sciences* cuenta con 97 proyectos de test y alcanza F1 = 0,450, frente a F1 = 0,711 en *Natural sciences* con 1.880 proyectos. Estas observaciones son compatibles con problemas de escasez de muestras y solapamiento temático, sin establecer una relación causal exacta.

Las matrices y métricas detalladas de TF-IDF se encuentran en [su sección](#4-representación-tf-idf) y en [sus resultados](tfidf/results/); la evaluación jerárquica de Word2Vec se describe en [la extensión correspondiente](#9-extensiones-jerarquía-euroscivoc-y-aportación-del-texto).

## 9. Extensiones: jerarquía EuroSciVoc y aportación del texto

Documentación específica: [README de la extensión](word2vec/extension_jerarquica/README.md).

### 9.1. Objetivo y arquitectura

Esta extensión estudia si aprovechar explícitamente la jerarquía de EuroSciVoc mejora la clasificación temática de proyectos CORDIS. Se compara la MLP plana optimizada de 39 categorías L2 con una arquitectura de dos etapas: una MLP que predice una de las seis raíces L1 y seis MLP especialistas que distinguen las subcategorías de cada raíz.

[![Arquitectura del clasificador jerárquico](word2vec/extension_jerarquica/figures/arquitectura_clasificador_jerarquico.png)](word2vec/extension_jerarquica/figures/arquitectura_clasificador_jerarquico.png)

*Figura 1. Arquitectura jerárquica. Cada proyecto se representa mediante un vector Word2Vec estandarizado de 200 dimensiones y se dirige exclusivamente al especialista de la raíz predicha. El especialista recibe el mismo vector de entrada, no las activaciones internas de la MLP L1.*

La hipótesis es que reducir el espacio de categorías facilita la discriminación entre subcategorías, aunque los errores de selección de la raíz pueden contrarrestar esta ventaja.

### 9.2. Metodología experimental

Se reutilizan los embeddings Word2Vec, el escalado, las particiones y los modelos L1 y L2 del [proyecto básico](word2vec/README.md). No se vuelve a ajustar la representación textual.

| Raíz L1 | Clases L2 | Train | Validación | Test |
| --- | --- | --- | --- | --- |
| Agricultural sciences | 4 | 453 | 97 | 97 |
| Engineering and technology | 11 | 4637 | 994 | 994 |
| Humanities | 5 | 803 | 172 | 171 |
| Medical and health sciences | 5 | 3594 | 770 | 770 |
| Natural sciences | 6 | 8765 | 1878 | 1880 |
| Social sciences | 8 | 4135 | 886 | 886 |
| **Total** | **39** | **22387** | **4797** | **4798** |

Cada especialista se entrena exclusivamente con los proyectos de su rama. Se reutilizan los hiperparámetros optimizados del modelo plano: arquitectura 200 → 256 → 128 → K, activaciones ReLU, Adam, learning rate 0.0005, batch size 256, 30 épocas, dropout y regularización L2 nulos y semilla 42. K representa el número de subcategorías de la rama. Se utiliza entropía cruzada con ponderación suavizada, calculada localmente como la raíz cuadrada de N/(K·N\_k), donde N\_k es la frecuencia de la clase en entrenamiento. Se conserva el checkpoint con mayor Macro-F1 de validación.

No se realiza una nueva búsqueda de hiperparámetros. Se comparan tres estrategias:

- **Plana:** predicción directa entre las 39 categorías L2.
- **Jerárquica:** selección de la raíz mediante la MLP L1 y predicción L2 mediante el especialista correspondiente.
- **Oráculo:** selección del especialista mediante la raíz verdadera. Es una referencia diagnóstica, no un sistema utilizable en inferencia real.

### 9.3. Entrenamiento de especialistas

| Especialista | Mejor época | Macro-F1 (%) | Accuracy (%) |
| --- | --- | --- | --- |
| Agricultural sciences | 10 | 43.90 | 76.29 |
| Engineering and technology | 9 | 48.10 | 60.87 |
| Humanities | 28 | 51.58 | 59.88 |
| Medical and health sciences | 14 | 50.91 | 65.84 |
| Natural sciences | 9 | 67.80 | 69.70 |
| Social sciences | 16 | 53.23 | 64.22 |

El entrenamiento completo duró 34.90 segundos en CPU en la sesión de Colab utilizada. Estas métricas de validación están condicionadas a conocer la raíz correcta y no son directamente comparables con las métricas globales del clasificador plano.

[Resultados de validación](word2vec/extension_jerarquica/results/resultados_validacion_especialistas.csv) · [Historial de entrenamiento](word2vec/extension_jerarquica/results/historial_especialistas.csv)

### 9.4. Evaluación sobre test

Las tres estrategias se evalúan sobre los mismos 4798 proyectos, calculando Macro-F1 sobre las 39 categorías y accuracy. Se verifica que el modelo plano reproduce sus resultados originales.

| Modelo | Macro-F1 (%) | Accuracy (%) | Aciertos | Errores |
| --- | --- | --- | --- | --- |
| MLP plana | **32.84** | **44.75** | 2147 | 2651 |
| MLP jerárquica | 29.73 | 44.50 | 2135 | 2663 |
| MLP jerárquica con oráculo | 49.74 | 65.94 | 3164 | 1634 |

La jerarquía rígida pierde 12 aciertos netos y 3.12 puntos porcentuales de Macro-F1 frente al modelo plano. El oráculo recupera 1029 aciertos respecto al sistema jerárquico real, evidenciando la importancia de la selección de la raíz.

[![Evaluación de la extensión jerárquica](word2vec/extension_jerarquica/figures/evaluacion_extension_jerarquica.png)](word2vec/extension_jerarquica/figures/evaluacion_extension_jerarquica.png)

*Figura 2. Comparación sobre test, intervalos de confianza pareados y descomposición de errores.*

[Resultados sobre test](word2vec/extension_jerarquica/results/comparacion_jerarquica_test.csv)

### 9.5. Incertidumbre estadística

Se aplica bootstrap pareado con 2000 remuestreos, semilla 42 y las mismas observaciones remuestreadas para ambos modelos. Se mantienen las 39 etiquetas al calcular Macro-F1. Los intervalos percentiles del 95 % corresponden a la diferencia jerárquica menos plana.

| Métrica | Diferencia (pp) | IC 95 % (pp) |
| --- | --- | --- |
| Macro-F1 | -3.1154 | [-5.1850, -0.7922] |
| Accuracy | -0.2501 | [-1.2719, 0.8962] |

La reducción de Macro-F1 es estadísticamente significativa bajo este procedimiento, mientras que el intervalo de accuracy incluye cero. Esto último no demuestra equivalencia entre los modelos. Los intervalos reflejan la incertidumbre del test para los modelos entrenados, no la variabilidad entre entrenamientos.

[Intervalos de confianza](word2vec/extension_jerarquica/results/bootstrap_jerarquico.csv) · [Remuestreos](word2vec/extension_jerarquica/results/remuestreos_bootstrap_jerarquico.csv)

### 9.6. Propagación de errores

| Resultado | Proyectos | Porcentaje del test |
| --- | --- | --- |
| Acierto completo | 2135 | 44.50 % |
| Error de raíz L1 | 1688 | 35.18 % |
| Error L2 con raíz correcta | 975 | 20.32 % |

La primera etapa alcanza una accuracy del 64.82 %, que constituye el límite superior de accuracy L2 para este sistema de selección rígida. Cuando la raíz es correcta, el especialista acierta el 68.65 % de los casos. Por tanto, la accuracy global es el producto de ambas tasas.

De los 2663 errores totales, el 63.39 % se origina en la primera etapa y el 36.61 % en la segunda. El oráculo recupera 1029 de los 1688 casos con raíz incorrecta; los restantes tampoco serían resueltos correctamente por el especialista adecuado.

[Descomposición de errores](word2vec/extension_jerarquica/results/propagacion_errores.csv)

### 9.7. Conclusiones y limitaciones

La clasificación jerárquica con selección rígida de la raíz no mejora la MLP plana en las condiciones estudiadas. La pérdida de Macro-F1 es significativa, mientras que la diferencia de accuracy no lo es. El experimento con oráculo muestra que los especialistas tienen potencial cuando se dispone de la raíz correcta, pero no demuestra por sí solo que la especialización sea superior a un clasificador plano condicionado a esa misma información.

La identificación de la raíz es el principal cuello de botella. Como limitaciones, los especialistas no se optimizaron individualmente, el sistema utiliza más parámetros totales que el clasificador plano y no se exploraron estrategias de enrutamiento probabilístico ni múltiples semillas para la extensión. Se mantiene la MLP plana como referencia Word2Vec para L2.

### 9.8. Reproducibilidad

El [notebook de la extensión](word2vec/extension_jerarquica/Extension_Jerarquica.ipynb) contiene la preparación de datos, entrenamiento, evaluación, bootstrap y generación de figuras. Está diseñado para Google Colab y reutiliza los archivos originales de `CORDIS_Word2Vec` en Google Drive, incluidos `word2vec_features.npz`, `jerarquia_EuroSciVoc.csv`, los checkpoints `mlp_L1.pth` y `mlp_optimizada.pth` y sus codificadores. El NPZ contiene las matrices estandarizadas y las etiquetas de las tres particiones originales; debe recuperarse del experimento básico, conservando el orden de las observaciones.

Los checkpoints y codificadores de los seis especialistas se incluyen en `modelos/`, las métricas en `results/` y las figuras PNG y SVG en `figures/`. Las predicciones individuales y el dataset no se publican. La extensión no dispone de un script CLI independiente; su ejecución experimental se realiza mediante el notebook.

### 9.9. Extensión adicional: ¿qué aporta el texto? (TF-IDF)

Documentación específica: [TF-IDF y extensión](tfidf/README.md) · [notebook](tfidf/notebooks/Extension_TF_IDF.ipynb) · [resultados](tfidf/results/extension/).

#### 9.9.1. Diseño del experimento

Se compararon tres configuraciones con las mismas 39 etiquetas y particiones: (A) solo metadatos administrativos, (B) solo texto mediante TF-IDF y (C) combinación TF-IDF + metadatos. En los tres casos se utilizó regresión logística, manteniendo el modelo de TF-IDF previo como referencia.

Los metadatos fueron: totalCost, ecMaxContribution, duración calculada como endDate − startDate en días, número de países distintos extraídos de countryContr y coordinatorCountry. Se descartaron variables temáticas y derivadas de la etiqueta, como topic, topic_title y euroSciVocCode, para evitar fugas de información. Los valores numéricos faltantes se imputaron por mediana y se estandarizaron; el país coordinador se imputó con el valor más frecuente y se codificó mediante one-hot. Todas las transformaciones se ajustaron solo con entrenamiento.

La representación administrativa generó 56 características, que, al concatenarse con las 13.248 de TF-IDF, produjeron una matriz dispersa de 13.304 columnas. La combinación fue una concatenación directa, sin ajuste separado del peso relativo de cada bloque.

#### 9.9.2. Selección de modelos en validación

| **Enfoque**         | **Mejor C** | **Accuracy validación** | **Macro-F1 validación** |
|---------------------|-------------|-------------------------|-------------------------|
| Solo metadatos      | 1           | 0,1324                  | 0,0234                  |
| Solo texto (TF-IDF) | 5           | 0,5097                  | 0,3567                  |
| Texto + metadatos   | 5           | 0,5045                  | 0,3564                  |

La regresión logística combinada se entrenó con solver saga, tol = 1e-3 y max_iter = 500; la referencia de solo texto utilizó el solver predeterminado de Scikit-learn y max_iter = 2000. Esta diferencia de optimización limita ligeramente la comparación estrictamente controlada entre ambos modelos.

#### 9.9.3. Resultados definitivos sobre test

| **Enfoque**         | **Accuracy test** | **Macro-F1 test** | **Weighted-F1 test** |
|---------------------|-------------------|-------------------|----------------------|
| Solo metadatos      | 0,1342            | 0,0234            | 0,0751               |
| Solo texto (TF-IDF) | 0,5177            | 0,3502            | 0,5077               |
| Texto + metadatos   | 0,5108            | 0,3411            | 0,5013               |

![comparacion macro f1 extension](tfidf/figures/comparacion_macro_f1_extension.png)

*Comparación de macro-F1 en test entre los tres enfoques de la extensión.*

#### 9.9.4. Incertidumbre y discusión

Se emplearon 1.000 remuestreos bootstrap pareados de los mismos 4.798 proyectos de test. La diferencia se definió como macro-F1(combinado) − macro-F1(texto).

| **Resultado**      | **Macro-F1** | **IC 95 %**         |
|--------------------|--------------|---------------------|
| Solo texto         | 0,3502       | [0,3294; 0,3675]  |
| Texto + metadatos  | 0,3411       | [0,3214; 0,3588]  |
| Diferencia pareada | −0,0091      | [−0,0204; 0,0024] |

El texto ofrece un rendimiento notablemente superior al de los metadatos empleados. Añadir estos metadatos no produjo una mejora puntual: el macro-F1 disminuyó 0,0091. Sin embargo, el intervalo de confianza pareado incluye cero, por lo que la diferencia no permite concluir que la combinación sea sistemáticamente peor. Esto no descarta que otras variables, pesos relativos o métodos de fusión puedan ser útiles.

## 10. Conclusiones y limitaciones globales

En el conjunto de pruebas L2, **BERT con fine-tuning** logra el mayor macro-F1 (0,4159) y accuracy (0,5977). Le sigue, según macro-F1, **TF-IDF con SVM lineal** (0,3575), mientras que **Word2Vec con MLP PyTorch** alcanza 0,3284. Al pasar al problema de seis clases L1, el orden de las mejores configuraciones se conserva: BERT con fine-tuning (0,6770), TF-IDF con SVM (0,6278) y Word2Vec con MLP (0,6033).

Dentro de **Word2Vec**, la MLP optimizada supera la regresión logística y el clasificador jerárquico rígido no mejora el macro-F1 de la MLP plana; el experimento con oráculo indica que la selección de la rama L1 es un cuello de botella de la arquitectura. En **TF-IDF**, la regresión logística consigue mayor accuracy que la SVM lineal en L2 (0,5177 frente a 0,5083), pero la SVM presenta un macro-F1 ligeramente superior (0,3575 frente a 0,3502). La clasificación directa L1 aumenta las métricas al reducir la granularidad, aunque se trata de una tarea diferente.

La extensión sobre metadatos muestra que **el texto es decisivo** para este conjunto de variables: macro-F1 0,3502 usando solo TF-IDF, frente a 0,0234 usando exclusivamente metadatos. La combinación logra 0,3411, con diferencia bootstrap pareada (combinado − texto) de −0,0091 e IC del 95 % [−0,0204; 0,0024]. Por ello **no se observa una mejora estadísticamente concluyente** al añadir los metadatos seleccionados.

**Limitaciones metodológicas:** el desequilibrio y la ambigüedad entre categorías dificultan la clasificación fina; el macro-F1 L1 y L2 describe tareas distintas. Los resultados entre representaciones no incluyen aún un contraste pareado integral, ni la comprobación documental fila a fila de particiones comunes. La correspondencia oficial de algunas etiquetas L1 usadas en TF-IDF requiere cotejo con `SciVocCodes.xlsx`. La reproducción local verificada por TF-IDF corresponde a regresión logística; BERT y el resto de scripts necesitan evidencias de ejecución e hiperparámetros documentados. Estas limitaciones no invalidan los resultados descriptivos, pero restringen el alcance de las afirmaciones comparativas.

## 11. Reproducibilidad y contribuciones

### 11.1. Ejecución

```
git clone https://github.com/100472846/CORDIS-Classification.git
cd CORDIS-Classification
```

No se publica `projects.xlsx`. Para Word2Vec, las instrucciones de instalación y ejecución se incluyen en el apartado 5.7 y en [la documentación específica](word2vec/README.md). La extensión se reproduce mediante [su notebook](word2vec/extension_jerarquica/Extension_Jerarquica.ipynb). El notebook de preparación compartido utiliza `random_state=42`, estratificación L2 y exportación de las tres particiones; véase también [data/README.md](data/README.md) cuando el archivo esté incorporado al repositorio.

**TF-IDF y extensión.** En [`tfidf/INSTRUCCIONES.md`](tfidf/INSTRUCCIONES.md) se documentan instalación, rutas locales y entrenamiento, evaluación y predicción; en [`tfidf/requirements.txt`](tfidf/requirements.txt) figuran las dependencias. Desde la raíz del repositorio, con Python 3.11 y entorno virtual activo:

```bash
python -m pip install -r tfidf/requirements.txt
python -c "import nltk; nltk.download('stopwords')"
python tfidf/train.py --data-dir data --model rl --output-dir tfidf/models
python tfidf/evaluate.py --data-dir data --models-dir tfidf/models --model rl --output-dir tfidf/results/reproduced
```

La prueba local de entrenamiento y evaluación de RL en Windows está realizada (Accuracy test ≈ 0,5177; Macro-F1 test ≈ 0,3501). Para entrenar todos los modelos configurados en los scripts se puede usar `--model all`, pero las ejecuciones locales de SVM y extensión **no se han verificado aún**. Los notebooks originales con selección de hiperparámetros y bootstrap están en [`tfidf/notebooks/`](tfidf/notebooks/). Los datos deben estar en `data/`, sin publicarse los ficheros originales.

**Alcance de la reproducción documentada.** Se conoce el procedimiento de generación de los CSV a partir del notebook EDA y se ha verificado la ejecución local de TF-IDF + RL en Windows. Para una reproducción integral del informe se necesitan además el notebook de preparación disponible en GitHub y las instrucciones y artefactos asociados a BERT y fine-tuning.

### 11.2. Contribuciones

| Integrante | Contribución |
| --- | --- |
| Rodrigo Ruiz Bustos | Word2Vec, regresión logística, MLP PyTorch, optimización, evaluación, análisis de incertidumbre y errores, clasificación L1, extensión jerárquica, scripts y documentación de reproducibilidad. |
| Trabajo común (autoría por confirmar) | Preparación de datos, construcción de etiquetas y partición estratificada. |
| Alin Nedelcu | TF-IDF, regresión logística, SVM L2/L1, extensión sobre texto y metadatos, análisis estadístico, notebooks, scripts y documentación específica de reproducibilidad. |
| Responsable de BERT (identificación por el equipo) | Embeddings contextuales, clasificación sobre BERT congelado y fine-tuning del Transformer. |

**Reconocimiento de autoría.** El reparto de la preparación común y la identificación formal del responsable de BERT deben confirmarse en la declaración de contribuciones que acompaña a la entrega. Las fuentes externas de código, modelos y material deben citarse junto a los recursos utilizados.
