# Fase 1. Carga, construcción de etiquetas y análisis exploratorio (CORDIS)

## Objetivo

Esta fase prepara el conjunto de proyectos H2020 de CORDIS para las tareas posteriores de clasificación temática. Se inspecciona la estructura de los datos, se construye una etiqueta única de segundo nivel de EuroSciVoc por proyecto, se analiza la distribución del conjunto y se generan particiones estratificadas para entrenamiento, validación y test.

## Datos de entrada

Se utilizan dos ficheros Excel:

- `projects.xlsx`: información de los proyectos H2020.
- `SciVocCodes.xlsx`: taxonomía EuroSciVoc y sus relaciones jerárquicas.

**Nota para reproducibilidad:** estos ficheros deben obtenerse por separado y cargarse en Colab cuando el notebook lo solicite. De acuerdo con las indicaciones del proyecto, `projects.xlsx` no debe incorporarse al repositorio público.

## Validación inicial

| Elemento | Resultado |
|---|---:|
| Proyectos originales | 35.378 |
| Variables | 19 |
| Registros de la taxonomía | 1.013 |
| Identificadores de proyecto duplicados | 0 |
| Resúmenes vacíos | 0 |

## Construcción de etiquetas

Para cada proyecto se recorren los códigos EuroSciVoc en el orden original y se selecciona el primer término que dispone de un antecesor válido de segundo nivel. Los proyectos que no tienen una etiqueta válida se descartan.

| Resultado | Valor |
|---|---:|
| Proyectos etiquetados | 31.982 |
| Proyectos descartados | 3.396 |
| Retención | 90,4008 % |
| Retención de referencia del enunciado | 90,31 % |
| Diferencia | 0,091 puntos porcentuales |
| Categorías de segundo nivel representadas | 39 |

La retención observada es muy próxima a la referencia indicada. Además, el notebook comprueba que los códigos distintos presentes en los proyectos tienen correspondencia en la taxonomía.

## Distribución de clases y baseline

La variable objetivo contiene 39 categorías. La categoría más frecuente es `biological sciences`. Si se predijera siempre la clase mayoritaria, la accuracy sería aproximadamente **10,83 %**. Este valor sirve como baseline simple para contextualizar los resultados de los modelos posteriores.

![Distribución de proyectos por categoría](docs/figures/distribucion_proyectos_por_categoria.png)

La distribución evidencia un desequilibrio entre clases. Por ello, en las fases de modelado será importante utilizar métricas como Macro-F1, además de accuracy, y examinar los resultados por categoría.

## Longitud de los resúmenes

Se estudia el número de palabras de los resúmenes mediante estadísticas descriptivas, un histograma y un diagrama de caja. Esta información ayuda a decidir cómo representar los textos en las siguientes fases, especialmente al utilizar modelos basados en Transformers con una longitud máxima de entrada.

![Distribución de la longitud de los resúmenes](docs/figures/longitud_resumenes.png)

## Evolución temporal y países coordinadores

Se analiza el año de inicio de los proyectos y se identifican los 15 países con mayor número de proyectos coordinados. La variable `coordinatorCountry` describe el país del coordinador; no equivale al conjunto completo de países participantes en cada proyecto.

![Proyectos por año y países coordinadores](docs/figures/distribucion_temporal_y_paises.png)

## Exploración preliminar del texto

Se calcula la frecuencia de términos presentes en los resúmenes tras aplicar una lista básica de palabras vacías. Este recuento es exploratorio y todavía puede contener términos genéricos propios de las descripciones de proyectos. No representa el preprocesamiento definitivo que se aplicará a TF-IDF ni a los modelos neuronales.

![Términos frecuentes](docs/figures/terminos_frecuentes.png)

## Ejemplos cualitativos

Se muestran ejemplos de resúmenes pertenecientes a las cinco categorías más frecuentes. Esta inspección permite valorar de forma preliminar la coherencia entre el texto y las etiquetas, aunque no constituye una validación manual exhaustiva de las 39 categorías.

## Partición de los datos

Se realiza una división estratificada con semilla fija:

| Partición | Proyectos | Porcentaje |
|---|---:|---:|
| Entrenamiento | 22.387 | 70 % |
| Validación | 4.797 | 15 % |
| Test | 4.798 | 15 % |
| **Total** | **31.982** | **100 %** |

La estratificación conserva, en la medida permitida por los tamaños de las clases, la distribución de etiquetas en las tres particiones. El conjunto de test queda reservado para la evaluación final de los modelos.

## Ficheros generados

El notebook exporta los siguientes CSV:

- `cordis_labeled_level2.csv`: conjunto completo con etiqueta de segundo nivel.
- `train.csv`: partición de entrenamiento.
- `validation.csv`: partición de validación.
- `test.csv`: partición de test.

Estos ficheros se utilizan en las fases posteriores. No se incluyen los datos originales ni los CSV derivados en este paquete de documentación.

## Reproducibilidad

1. Abrir `notebooks/01_EDA_y_construccion_etiquetas_comentado.ipynb` en Google Colab.
2. Cargar `projects.xlsx` y `SciVocCodes.xlsx` cuando se solicite.
3. Ejecutar las celdas en orden.
4. Descargar o conservar los CSV generados para las siguientes fases.

## Observaciones y limitaciones

- La etiqueta asignada es la primera categoría válida de segundo nivel según el orden original de los términos EuroSciVoc del proyecto; no es una etiqueta revisada manualmente para cada proyecto.
- La distribución de clases está desequilibrada.
- La lista de palabras vacías usada en la exploración textual es deliberadamente básica.
- Los ejemplos cualitativos se limitan a las cinco clases más frecuentes.
- La categoría de país corresponde al coordinador del proyecto.

## Estructura de esta entrega

```text
Fase1_GitHub/
├── README.md
├── notebooks/
│   └── 01_EDA_y_construccion_etiquetas_comentado.ipynb
└── docs/
    └── figures/
        ├── distribucion_proyectos_por_categoria.png
        ├── longitud_resumenes.png
        ├── distribucion_temporal_y_paises.png
        └── terminos_frecuentes.png
```
