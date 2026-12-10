# Extensión: clasificación jerárquica EuroSciVoc

## 1. Objetivo y arquitectura

Esta extensión estudia si aprovechar explícitamente la jerarquía de EuroSciVoc mejora la clasificación temática de proyectos CORDIS. Se compara la MLP plana optimizada de 39 categorías L2 con una arquitectura de dos etapas: una MLP que predice una de las seis raíces L1 y seis MLP especialistas que distinguen las subcategorías de cada raíz.

![Arquitectura del clasificador jerárquico](figures/arquitectura_clasificador_jerarquico.png)

*Figura 1. Arquitectura jerárquica. Cada proyecto se representa mediante un vector Word2Vec estandarizado de 200 dimensiones y se dirige exclusivamente al especialista de la raíz predicha. El especialista recibe el mismo vector de entrada, no las activaciones internas de la MLP L1.*

La hipótesis es que reducir el espacio de categorías facilita la discriminación entre subcategorías, aunque los errores de selección de la raíz pueden contrarrestar esta ventaja.

## 2. Metodología experimental

Se reutilizan los embeddings Word2Vec, el escalado, las particiones y los modelos L1 y L2 del [proyecto básico](../README.md). No se vuelve a ajustar la representación textual.

| Raíz L1 | Clases L2 | Train | Validación | Test |
|---|---:|---:|---:|---:|
| Agricultural sciences | 4 | 453 | 97 | 97 |
| Engineering and technology | 11 | 4637 | 994 | 994 |
| Humanities | 5 | 803 | 172 | 171 |
| Medical and health sciences | 5 | 3594 | 770 | 770 |
| Natural sciences | 6 | 8765 | 1878 | 1880 |
| Social sciences | 8 | 4135 | 886 | 886 |
| **Total** | **39** | **22387** | **4797** | **4798** |

Cada especialista se entrena exclusivamente con los proyectos de su rama. Se reutilizan los hiperparámetros optimizados del modelo plano: arquitectura 200 → 256 → 128 → K, activaciones ReLU, Adam, learning rate 0.0005, batch size 256, 30 épocas, dropout y regularización L2 nulos y semilla 42. K representa el número de subcategorías de la rama. Se utiliza entropía cruzada con ponderación suavizada, calculada localmente como la raíz cuadrada de N/(K·N_k), donde N_k es la frecuencia de la clase en entrenamiento. Se conserva el checkpoint con mayor Macro-F1 de validación.

No se realiza una nueva búsqueda de hiperparámetros. Se comparan tres estrategias:

- **Plana:** predicción directa entre las 39 categorías L2.
- **Jerárquica:** selección de la raíz mediante la MLP L1 y predicción L2 mediante el especialista correspondiente.
- **Oráculo:** selección del especialista mediante la raíz verdadera. Es una referencia diagnóstica, no un sistema utilizable en inferencia real.

## 3. Entrenamiento de especialistas

| Especialista | Mejor época | Macro-F1 (%) | Accuracy (%) |
|---|---:|---:|---:|
| Agricultural sciences | 10 | 43.90 | 76.29 |
| Engineering and technology | 9 | 48.10 | 60.87 |
| Humanities | 28 | 51.58 | 59.88 |
| Medical and health sciences | 14 | 50.91 | 65.84 |
| Natural sciences | 9 | 67.80 | 69.70 |
| Social sciences | 16 | 53.23 | 64.22 |

El entrenamiento completo duró 34.90 segundos en CPU en la sesión de Colab utilizada. Estas métricas de validación están condicionadas a conocer la raíz correcta y no son directamente comparables con las métricas globales del clasificador plano.

[Resultados de validación](results/resultados_validacion_especialistas.csv) · [Historial de entrenamiento](results/historial_especialistas.csv)

## 4. Evaluación sobre test

Las tres estrategias se evalúan sobre los mismos 4798 proyectos, calculando Macro-F1 sobre las 39 categorías y accuracy. Se verifica que el modelo plano reproduce sus resultados originales.

| Modelo | Macro-F1 (%) | Accuracy (%) | Aciertos | Errores |
|---|---:|---:|---:|---:|
| MLP plana | **32.84** | **44.75** | 2147 | 2651 |
| MLP jerárquica | 29.73 | 44.50 | 2135 | 2663 |
| MLP jerárquica con oráculo | 49.74 | 65.94 | 3164 | 1634 |

La jerarquía rígida pierde 12 aciertos netos y 3.12 puntos porcentuales de Macro-F1 frente al modelo plano. El oráculo recupera 1029 aciertos respecto al sistema jerárquico real, evidenciando la importancia de la selección de la raíz.

![Evaluación de la extensión jerárquica](figures/evaluacion_extension_jerarquica.png)

*Figura 2. Comparación sobre test, intervalos de confianza pareados y descomposición de errores.*

[Resultados sobre test](results/comparacion_jerarquica_test.csv)

## 5. Incertidumbre estadística

Se aplica bootstrap pareado con 2000 remuestreos, semilla 42 y las mismas observaciones remuestreadas para ambos modelos. Se mantienen las 39 etiquetas al calcular Macro-F1. Los intervalos percentiles del 95 % corresponden a la diferencia jerárquica menos plana.

| Métrica | Diferencia (pp) | IC 95 % (pp) |
|---|---:|---:|
| Macro-F1 | -3.1154 | [-5.1850, -0.7922] |
| Accuracy | -0.2501 | [-1.2719, 0.8962] |

La reducción de Macro-F1 es estadísticamente significativa bajo este procedimiento, mientras que el intervalo de accuracy incluye cero. Esto último no demuestra equivalencia entre los modelos. Los intervalos reflejan la incertidumbre del test para los modelos entrenados, no la variabilidad entre entrenamientos.

[Intervalos de confianza](results/bootstrap_jerarquico.csv) · [Remuestreos](results/remuestreos_bootstrap_jerarquico.csv)

## 6. Propagación de errores

| Resultado | Proyectos | Porcentaje del test |
|---|---:|---:|
| Acierto completo | 2135 | 44.50 % |
| Error de raíz L1 | 1688 | 35.18 % |
| Error L2 con raíz correcta | 975 | 20.32 % |

La primera etapa alcanza una accuracy del 64.82 %, que constituye el límite superior de accuracy L2 para este sistema de selección rígida. Cuando la raíz es correcta, el especialista acierta el 68.65 % de los casos. Por tanto, la accuracy global es el producto de ambas tasas.

De los 2663 errores totales, el 63.39 % se origina en la primera etapa y el 36.61 % en la segunda. El oráculo recupera 1029 de los 1688 casos con raíz incorrecta; los restantes tampoco serían resueltos correctamente por el especialista adecuado.

[Descomposición de errores](results/propagacion_errores.csv)

## 7. Conclusiones y limitaciones

La clasificación jerárquica con selección rígida de la raíz no mejora la MLP plana en las condiciones estudiadas. La pérdida de Macro-F1 es significativa, mientras que la diferencia de accuracy no lo es. El experimento con oráculo muestra que los especialistas tienen potencial cuando se dispone de la raíz correcta, pero no demuestra por sí solo que la especialización sea superior a un clasificador plano condicionado a esa misma información.

La identificación de la raíz es el principal cuello de botella. Como limitaciones, los especialistas no se optimizaron individualmente, el sistema utiliza más parámetros totales que el clasificador plano y no se exploraron estrategias de enrutamiento probabilístico ni múltiples semillas para la extensión. Se mantiene la MLP plana como referencia Word2Vec para L2.

## 8. Reproducibilidad

El [notebook de la extensión](Extension_Jerarquica.ipynb) contiene la preparación de datos, entrenamiento, evaluación, bootstrap y generación de figuras. Está diseñado para Google Colab y reutiliza los archivos originales de `CORDIS_Word2Vec` en Google Drive, incluidos `word2vec_features.npz`, `jerarquia_EuroSciVoc.csv`, los checkpoints `mlp_L1.pth` y `mlp_optimizada.pth` y sus codificadores. El NPZ contiene las matrices estandarizadas y las etiquetas de las tres particiones originales; debe recuperarse del experimento básico, conservando el orden de las observaciones.

Los checkpoints y codificadores de los seis especialistas se incluyen en `modelos/`, las métricas en `results/` y las figuras PNG y SVG en `figures/`. Las predicciones individuales y el dataset no se publican. La extensión no dispone de un script CLI independiente; su ejecución experimental se realiza mediante el notebook.
