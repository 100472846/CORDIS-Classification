# Análisis temático de proyectos de investigación financiados por H2020

## 1. Descripción del proyecto

Este proyecto estudia la clasificación temática de resúmenes de proyectos de investigación financiados por el programa **Horizon 2020 (H2020)**. Se utilizan las categorías jerárquicas de **EuroSciVoc** como etiquetas objetivo y se comparan distintas estrategias basadas en BERT para clasificar los proyectos.

Se desarrollan dos tareas:

- **Segundo nivel:** clasificación en 39 categorías EuroSciVoc.
- **Primer nivel:** clasificación en 6 grandes áreas científicas, obtenidas a partir del ancestro de primer nivel de cada categoría de segundo nivel.

El trabajo compara clasificadores entrenados sobre embeddings BERT congelados con el ajuste completo (*fine-tuning*) del modelo BERT.

## 2. Datos y particiones

Se utilizan 31.982 proyectos etiquetados, distribuidos en tres particiones:

| Partición | Proyectos |
|---|---:|
| Entrenamiento | 22.387 |
| Validación | 4.797 |
| Test | 4.798 |
| **Total** | **31.982** |

Para el experimento de segundo nivel se consideran 39 categorías EuroSciVoc. En el experimento de primer nivel, las etiquetas se agrupan en seis categorías utilizando la jerarquía recogida en `SciVocCodes.xlsx`.

La distribución de entrenamiento de las seis categorías de primer nivel es:

| Categoría | Proyectos de entrenamiento | Código EuroSciVoc |
|---|---:|---:|
| Ciencias naturales | 8.765 | 23 |
| Ingeniería y tecnología | 4.637 | 25 |
| Ciencias sociales | 4.135 | 29 |
| Ciencias médicas y de la salud | 3.594 | 21 |
| Humanidades | 803 | 31 |
| Ciencias agrícolas | 453 | 27 |

## 3. Funcionamiento del modelo BERT

BERT (Bidirectional Encoder Representations from Transformers) es un modelo de lenguaje basado en la arquitectura Transformer, diseñado para obtener representaciones contextuales del texto. A diferencia de los métodos tradicionales de representación textual, que asignan un valor o vector a cada palabra independientemente de su contexto, BERT tiene en cuenta las relaciones entre las palabras de una secuencia para construir sus representaciones.

Su principal característica es el procesamiento bidireccional del lenguaje. Esto significa que, al representar una palabra, el modelo utiliza simultáneamente la información de las palabras que aparecen antes y después de ella. De esta manera, una misma palabra puede obtener representaciones diferentes dependiendo del contexto en el que aparezca.

### 3.1. Arquitectura y procesamiento del texto

El funcionamiento de BERT comienza con la tokenización del texto. El contenido se divide en unidades denominadas tokens, que pueden corresponder a palabras completas o fragmentos de palabras. A continuación, cada token se transforma en una representación numérica que incorpora información sobre el propio token y su posición dentro de la secuencia.

Estas representaciones se procesan mediante una serie de capas Transformer Encoder. En cada capa se utiliza el mecanismo de self-attention (autoatención), que permite al modelo identificar las relaciones entre los distintos tokens de una secuencia y asignar diferentes niveles de importancia a la información que aportan. Como resultado, cada token obtiene una representación contextualizada que depende del conjunto del texto.

BERT se preentrena sobre grandes cantidades de texto mediante tareas de aprendizaje autosupervisado. En su entrenamiento original se emplea principalmente el objetivo de Masked Language Modeling (MLM), que consiste en ocultar determinados tokens y entrenar al modelo para predecirlos a partir del contexto restante. Este proceso permite aprender patrones lingüísticos y relaciones semánticas sin necesitar etiquetas manuales para cada texto.

### 3.2. Adaptación a la clasificación de textos

Una vez preentrenado, BERT puede utilizarse para diferentes tareas de procesamiento del lenguaje natural. En clasificación de textos, se incorpora una capa clasificadora que utiliza la información contextual generada por el modelo para asignar una categoría al documento.

En este proyecto se ha utilizado bert-base-uncased, una variante de BERT Base que procesa el texto en minúsculas. Este modelo genera representaciones de 768 dimensiones para cada token y admite secuencias de hasta 512 tokens en nuestra configuración experimental.

Se han explorado dos estrategias de utilización:

- **BERT congelado**: se mantienen fijos los parámetros del modelo preentrenado y se extraen representaciones vectoriales de los textos. Para obtener un único vector por proyecto, se aplica mean pooling, que calcula la media de las representaciones de los tokens válidos, excluyendo las posiciones de relleno mediante la máscara de atención. Los vectores resultantes, de 768 dimensiones, se utilizan posteriormente como entrada de clasificadores independientes, concretamente regresión logística y una red neuronal MLP.

- **BERT fine-tuning**: se añade una capa de clasificación al modelo y se ajustan los parámetros de BERT durante el entrenamiento con los proyectos etiquetados. De esta forma, el modelo adapta las representaciones que genera a las características específicas de la tarea de clasificación temática. Se realizaron experimentos tanto con las 39 categorías EuroSciVoc de segundo nivel como con las 6 categorías de primer nivel.

En conjunto, BERT permite aprovechar información contextual y semántica del lenguaje para representar los resúmenes de los proyectos y clasificarlos según su temática.

## 4. Representaciones de texto: BERT congelado

En el primer enfoque se utiliza `google-bert/bert-base-uncased` como extractor de características. Los parámetros de BERT permanecen congelados y cada resumen se representa mediante un vector de **768 dimensiones**.

Se obtiene la última capa oculta y se aplica *masked mean pooling* sobre los tokens no-padding. La longitud máxima de entrada es de 512 tokens. El análisis de 31.982 resúmenes tokenizados muestra una media de 354,75 tokens, una mediana de 366 y un máximo de 838; únicamente 28 documentos (0,09 %) superan el límite de 512 tokens y se truncan.

![Distribución de longitud de los proyectos en tokens](docs/figures/distribucion_longitud_tokens.png)

Los embeddings se guardan en `bert_embeddings.npz` para reutilizarlos en los experimentos de regresión logística y MLP, evitando recalcular la extracción.

### 4.1. Regresión logística: optimización

Se evalúan ocho configuraciones con:

- `C`: 0,01; 0,1; 1; 10.
- `class_weight`: `None` o `balanced`.

La selección se realiza mediante Macro-F1 en validación. La mejor configuración es **C = 1 y `class_weight = None`**, con Macro-F1 de validación **0,3070**.

| C | class_weight | Macro-F1 (validación) |
|---:|---|---:|
| 1,00 | None | 0,307000 |
| 1,00 | balanced | 0,305531 |
| 0,10 | balanced | 0,290810 |
| 10,00 | None | 0,288167 |
| 10,00 | balanced | 0,287991 |
| 0,10 | None | 0,274255 |
| 0,01 | balanced | 0,257610 |
| 0,01 | None | 0,194356 |

En test, el modelo obtiene **Accuracy = 0,4591** y **Macro-F1 = 0,2968**.

![Matriz de confusión de la regresión logística](docs/figures/matriz_confusion_regresion_logistica.png)

### 4.2. MLP: optimización

El MLP recibe los embeddings de 768 dimensiones y contiene una capa oculta con activación ReLU, Dropout y una salida de 39 neuronas. Se exploran 8 configuraciones variando el tamaño de la capa oculta, Dropout y tasa de aprendizaje; el tamaño de lote se mantiene en 128.

| Neuronas ocultas | Dropout | Learning rate | Batch | Macro-F1 validación | Mejor época |
|---:|---:|---:|---:|---:|---:|
| 256 | 0,2 | 0,001 | 128 | 0,307799 | 31 |
| 128 | 0,2 | 0,001 | 128 | 0,293543 | 35 |
| 256 | 0,5 | 0,001 | 128 | 0,278991 | 48 |
| 128 | 0,5 | 0,001 | 128 | 0,264001 | 47 |
| 256 | 0,2 | 0,0001 | 128 | 0,260327 | 48 |
| 256 | 0,5 | 0,0001 | 128 | 0,233140 | 47 |
| 128 | 0,2 | 0,0001 | 128 | 0,231201 | 48 |
| 128 | 0,5 | 0,0001 | 128 | 0,215920 | 49 |

La mejor configuración utiliza **256 neuronas ocultas, Dropout = 0,2 y learning rate = 0,001**, con Macro-F1 de validación **0,307799**.

![Evolución de la pérdida y del Macro-F1 de validación del MLP](docs/figures/entrenamiento_mlp.png)

En test, el MLP obtiene **Accuracy = 0,4654**, **Macro-F1 = 0,2854** y **Weighted-F1 = 0,4525**. Aunque su Accuracy supera ligeramente a la de la regresión logística, su Macro-F1 es inferior.

Matriz de confusión absoluta del MLP:

![Matriz de confusión absoluta del MLP](docs/figures/matriz_confusion_mlp.png)

Matriz de confusión normalizada del MLP:

![Matriz de confusión normalizada del MLP](docs/figures/matriz_confusion_mlp_normalizada.png)

## 5. BERT Fine-tuning: clasificación de segundo nivel

A diferencia del enfoque anterior, aquí se ajustan los pesos del propio Transformer para clasificar directamente los resúmenes en las 39 categorías EuroSciVoc de segundo nivel.

Se utiliza `google-bert/bert-base-uncased`, una longitud máxima de 512 tokens y una capa de clasificación de 39 salidas. El entrenamiento se realiza en GPU con precisión mixta `fp16`, hasta cinco épocas, learning rate de `2e-5`, weight decay de `0,01`, batch por dispositivo de 8 y acumulación de gradientes de 2 (batch efectivo de 16). Se evalúa y guarda un checkpoint cada 500 pasos y se selecciona el modelo según Macro-F1 de validación.

El mejor checkpoint es `checkpoint-6500`, con **Macro-F1 de validación = 0,4177**.

| Métrica en test | Resultado |
|---|---:|
| Accuracy | 0,5977 (59,77 %) |
| Macro-F1 | 0,4159 |
| Weighted-F1 | 0,5891 |
| Test loss | 1,5273 |
| Proyectos de test | 4.798 |
| Categorías | 39 |


![Matriz de confusión normalizada de BERT Fine-tuning de segundo nivel](docs/figures/matriz_confusion_bert_finetuning_nivel2_normalizada.png)

Entre las confusiones más frecuentes se encuentran 73 → 47 y 35 → 49 (31 proyectos cada una), 49 → 35 (30), 73 → 43 (25) y 91 → 47 (22).

## 6. BERT Fine-tuning: clasificación de primer nivel

Se agrupan las 39 categorías de segundo nivel en sus seis categorías EuroSciVoc de primer nivel. Se mantienen las mismas particiones y los mismos resúmenes tokenizados; cambia la granularidad de la variable objetivo.

Se entrena una nueva instancia de `google-bert/bert-base-uncased` con seis salidas. Se mantiene la configuración del experimento de segundo nivel: cinco épocas máximas, learning rate `2e-5`, weight decay `0,01`, batch por dispositivo 8, acumulación de gradientes 2 y precisión mixta `fp16`.

El mejor checkpoint es `checkpoint-4000`, con **Macro-F1 de validación = 0,6677**.

| Categoría | Precision | Recall | F1 | Soporte |
|---|---:|---:|---:|---:|
| Ciencias médicas y de la salud | 0,7460 | 0,7935 | 0,7690 | 770 |
| Ciencias naturales | 0,7245 | 0,7862 | 0,7541 | 1.880 |
| Ingeniería y tecnología | 0,7013 | 0,6660 | 0,6832 | 994 |
| Ciencias agrícolas | 0,4474 | 0,5258 | 0,4834 | 97 |
| Ciencias sociales | 0,7907 | 0,6140 | 0,6912 | 886 |
| Humanidades | 0,6425 | 0,7251 | 0,6813 | 171 |

| Métrica en test | Resultado |
|---|---:|
| Accuracy | 0,7232 (72,32 %) |
| Macro-F1 | 0,6770 |
| Weighted-F1 | 0,7221 |
| Test loss | 0,7712 |
| Proyectos de test | 4.798 |
| Categorías | 6 |

Ciencias médicas y de la salud y ciencias naturales presentan los mejores F1. Ciencias agrícolas obtiene el resultado más bajo y también el menor soporte (97 proyectos), por lo que debe interpretarse con cautela.

![Matriz de confusión de BERT Fine-tuning de primer nivel](docs/figures/matriz_confusion_bert_finetuning_nivel1.png)

## 7. Comparación de resultados

### 7.1. Modelos sobre las 39 categorías de segundo nivel

| Modelo | Accuracy (test) | Macro-F1 (test) | Weighted-F1 (test) |
|---|---:|---:|---:|
| BERT + Regresión Logística optimizada | 0,4591 | 0,2968 | — |
| BERT + MLP optimizado | 0,4654 | 0,2854 | 0,4525 |
| BERT Fine-tuning | 0,5977 | 0,4159 | 0,5891 |

BERT Fine-tuning obtiene el mejor resultado en las dos métricas agregadas mostradas: Accuracy y Macro-F1. En particular, su Macro-F1 supera al de los clasificadores entrenados sobre embeddings congelados.

### 7.2. Comparación entre niveles de la taxonomía

| Granularidad | Número de clases | Accuracy (test) | Macro-F1 (test) |
|---|---:|---:|---:|
| Segundo nivel | 39 | 0,5977 | 0,4159 |
| Primer nivel | 6 | 0,7232 | 0,6770 |

El aumento de las métricas al pasar de 39 a 6 clases corresponde a una tarea menos granular. No debe interpretarse como una mejora del mismo problema de clasificación, sino como el efecto de agrupar categorías específicas en áreas científicas más amplias.

## 8. Interpretación y limitaciones

- El desequilibrio entre categorías hace necesario priorizar Macro-F1 y acompañarlo de Accuracy, Weighted-F1 y métricas por clase.
- Las clases minoritarias tienen pocos ejemplos en test y sus estimaciones de precision, recall y F1 pueden ser inestables.
- El fine-tuning completo de BERT mejora los resultados de clasificación de segundo nivel frente a los clasificadores entrenados sobre embeddings congelados.
- La clasificación de primer nivel obtiene métricas mayores, pero resuelve una tarea distinta y más general.
- Las etiquetas EuroSciVoc se construyen a partir de los términos asociados a los propios proyectos. Por tanto, las métricas evalúan la reproducción de esas etiquetas y no constituyen una validación independiente frente a anotaciones expertas.

## 9. Estructura de los archivos

Una estructura recomendada para el repositorio es:

```text
PROYECTO_DATOS/
├── README.md
├── notebooks/
│   ├── 01_EDA_y_construccion_etiquetas.ipynb
│   ├── 02_BERT_Embeddings.ipynb
│   ├── 03_BERT_LogReg_Optimizacion.ipynb
│   ├── 04_BERT_MLP_Optimizacion.ipynb
│   └── 05_BERT_Finetuning_Y_Nivel_1.ipynb
└── docs/
    └── figures/
        ├── distribucion_longitud_tokens.png
        ├── entrenamiento_mlp.png
        ├── matriz_confusion_regresion_logistica.png
        ├── matriz_confusion_mlp.png
        ├── matriz_confusion_mlp_normalizada.png
        ├── matriz_confusion_bert_finetuning_nivel2_normalizada.png
        └── matriz_confusion_bert_finetuning_nivel1.png
```

## 9. Datos necesarios para ejecutar los notebooks

Los notebooks requieren los archivos de datos generados durante el proyecto:

- `train.csv`, `validation.csv` y `test.csv`: particiones utilizadas para los experimentos.
- `SciVocCodes.xlsx`: taxonomía EuroSciVoc, necesaria para construir las etiquetas de primer nivel.
- `bert_embeddings.npz`: embeddings BERT precalculados, necesarios para los experimentos de regresión logística y MLP.

El archivo `bert_embeddings.npz` se genera en el notebook de extracción de embeddings.

## 10. Reproducibilidad

Los experimentos utilizan las particiones train/validation/test fijadas durante la preparación de datos y seleccionan los modelos mediante Macro-F1 en validación. El conjunto de test se reserva para la evaluación final.

Para reproducir los experimentos:

1. Clonar o descargar el repositorio.
2. Abrir los notebooks en Google Colab.
3. Proporcionar los archivos de entrada indicados en cada notebook.
4. Ejecutar las celdas en orden. Para los notebooks de regresión logística y MLP, cargar el archivo `bert_embeddings.npz` ya generado evita repetir la extracción de embeddings.
5. Consultar las métricas, tablas y matrices de confusión generadas.

